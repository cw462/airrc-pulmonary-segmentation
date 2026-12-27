"""Supervisor contract tests. Never run nvidia-smi or any real training process."""
import contextlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run as app


class Launch(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        p=Path(temp.name)
        root=p/'job'
        root.mkdir()
        src=p/'source'
        src.mkdir()
        site=p/'site_local.py'
        for f in (src/'val_v2.py',src/'data_v2.py',site):
            f.touch()
        self.args=SimpleNamespace(mode='run',src=src,site=site,out=root,arms='both',gpus='auto')
        self.rows=[['0','GPU-busy','24000','23999','0'],['1','GPU-aa','24000','23900','1'],
                   ['2','GPU-bb','24000','23000','2'],['3','GPU-cc','24000','22999','12'],
                   ['4','GPU-dd','24000','9999','0']]
        self.calls=[]
        self.events=[]
        self.fail=set()
        self.mocks=contextlib.ExitStack()
        self.addCleanup(self.mocks.close)
        self.mocks.enter_context(patch.dict(os.environ,{'HOME':str(p)},clear=True))
        self.mocks.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.mocks.enter_context(patch.object(app.tempfile,'gettempdir',return_value=str(p)))
        self.query=self.mocks.enter_context(patch.object(app,'query',side_effect=self.inventory))
        self.summary=self.mocks.enter_context(patch.object(app,'overview'))
        self.mocks.enter_context(patch.object(app.time,'sleep'))
        self.mocks.enter_context(patch.object(app.subprocess,'Popen',side_effect=self.spawn))

    def inventory(self,fields):
        return self.rows if fields.startswith('gpu=') else [['GPU-busy']]

    def spawn(self,cmd,**opts):
        arm=cmd[cmd.index('--arm')+1]
        self.calls.append((cmd,opts))
        self.events.append('started '+arm)
        report=Path(cmd[cmd.index('--out')+1])/'report'/'REPORT.md'
        report.parent.mkdir(parents=True,exist_ok=True)
        def done():
            self.events.append('finished '+arm)
            if arm in self.fail:
                return 1
            report.write_text('simulation')
            return 0
        return SimpleNamespace(pid=999,poll=done)

    def test_idle_visibility(self):
        self.assertEqual(app.idle_cards('auto'),['GPU-aa','GPU-bb'])
        self.assertEqual(app.idle_cards('2,GPU-aa'),['GPU-bb','GPU-aa'])
        for s in ('0','3','4','1,GPU-aa','0,1,2','-1'):
            with self.assertRaises(RuntimeError):
                app.idle_cards(s)
        for key in ('CUDA_VISIBLE_DEVICES','SLURM_STEP_GPUS','NVIDIA_VISIBLE_DEVICES','SLURM_JOB_GPUS'):
            with patch.dict(os.environ,{key:'2'}):
                self.assertEqual(app.idle_cards('auto'),['GPU-bb'])
                with self.assertRaises(RuntimeError): app.idle_cards('1')
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':''}):
            self.assertEqual(app.idle_cards('auto'),[])

    def test_dual_and_report(self):
        app.supervise(self.args,123)
        self.assertEqual(self.events[:2],['started H2','started H3'])
        for (cmd,opts),arm,uuid in zip(self.calls,app.ARMS,['GPU-aa','GPU-bb']):
            self.assertEqual(cmd[2:],['-m','h23run.worker','--arm',arm,'--out',
                str(self.args.out/arm),'--src',str(self.args.src),'--site',str(self.args.site)])
            self.assertEqual(opts['env']['CUDA_VISIBLE_DEVICES'],uuid)
            self.assertEqual(opts['pass_fds'][0],123)
        self.args.mode='report'
        self.query.reset_mock()
        app.supervise(self.args,123)
        self.summary.assert_called_with(self.args.out,False)
        self.query.assert_not_called()

    def test_single_failure_isolation_and_resume(self):
        self.args.gpus='1'
        self.fail.add('H2')
        with self.assertRaises(SystemExit):
            app.supervise(self.args,123)
        self.assertEqual(self.events,['started H2','finished H2','started H3','finished H3'])
        status=self.args.out/'tasks.json'
        self.assertEqual(app.read(status)['H2']['state'],'failed')
        self.assertEqual(app.read(status)['H3']['state'],'complete')
        self.fail.clear()
        self.args.arms='H2'
        app.supervise(self.args,123)
        self.assertTrue(all(r['state']=='complete' for r in app.read(status).values()))
        self.assertEqual(len(self.calls),3)

    def test_reservation(self):
        self.args.gpus='auto'
        first=app.reserve('auto',1)
        try:
            other=app.reserve('auto',2)
            try:
                self.assertEqual([r[0] for r in other],['GPU-bb'])
            finally:
                for _,fd in other:os.close(fd)
        finally:
            for _,fd in first:os.close(fd)

    def test_smoke_and_wrong_folder(self):
        self.args.mode='smoke'
        self.args.src=None
        legacy=self.args.out/'h1_job.json'
        legacy.touch()
        with self.assertRaises(ValueError):app.supervise(self.args,123)
        legacy.unlink()
        app.supervise(self.args,123)
        self.assertEqual(len(self.calls),2)
        for cmd,opts in self.calls:
            self.assertIn('--demo',cmd)
            self.assertNotIn('--src',cmd)
            self.assertEqual(opts['env']['CUDA_VISIBLE_DEVICES'],'')
        self.query.assert_not_called()
        self.summary.assert_called_once_with(self.args.out,True)


if __name__=='__main__':
    unittest.main()
