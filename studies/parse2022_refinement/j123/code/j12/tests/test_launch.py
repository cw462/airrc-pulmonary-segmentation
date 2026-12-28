"""Launcher safety and scheduling tests, no GPU or user data required."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run


def fake_query(fields):
    if fields.startswith('compute-apps='):
        return [['GPU-BUSY']]
    return [['0','GPU-AAAA','24000','23900','1'],['1','GPU-BBBB','24000','23100','0'],
            ['2','GPU-BUSY','24000','23900','0'],['3','GPU-FULL','24000','5000','3']]


class LauncherTest(unittest.TestCase):
    def test_gpu_visibility_and_busy(self):
        with patch.object(run,'query',side_effect=fake_query), patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0,1,2,3'}):
            self.assertEqual(run.resolve(['0','1']),['GPU-AAAA','GPU-BBBB'])
            with self.assertRaises(ValueError):
                run.resolve(['GPU-AAAA','0'])
            with self.assertRaises(RuntimeError):
                run.require_idle(['GPU-BUSY'])
            with self.assertRaises(RuntimeError):
                run.require_idle(['GPU-AAAA','GPU-FULL'])
            run.require_idle(['GPU-AAAA','GPU-BBBB'])
            os.environ['CUDA_VISIBLE_DEVICES']='GPU-BBBB'
            with self.assertRaises(ValueError):
                run.resolve(['0'])
            self.assertEqual(run.resolve(['1']),['GPU-BBBB'])

    def test_resume_binding(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            (root/'J1').mkdir()
            (root/'J1/config.json').write_text(json.dumps(dict(arm='J1',demo=False,gpu_uuid='GPU-BBBB')))
            devices = ['GPU-AAAA','GPU-BBBB']
            assigned = run.assignments(root,['J1','J2','Vmatch'],devices,{})
            self.assertEqual(assigned,{'J1':'GPU-BBBB','J2':'GPU-BBBB','Vmatch':'GPU-AAAA'})
            with self.assertRaises(ValueError):
                run.assignments(root,['J1'],['GPU-AAAA'],{})
            with self.assertRaises(ValueError):
                run.assignments(root,['J1'],devices,{'J1':'GPU-AAAA'})

    def test_parallel_queue(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            args=SimpleNamespace(out=root,mode='run',src=root/'src',f3=root/'F3.json',
                                 gpus=['0','1'],arms=['J1','J2','Vmatch'])
            live=set()
            order=[]
            class Proc:
                pid=42
                def __init__(self,cmd,env,pass_fds,**kw):
                    self.uid=env['CUDA_VISIBLE_DEVICES']
                    if self.uid in live or len(pass_fds)!=2:
                        raise AssertionError('Duplicate GPU or missing lock')
                    live.add(self.uid)
                    self.name=cmd[cmd.index('--arm')+1]
                    order.append((self.name,self.uid,len(live)))
                    self.out=Path(cmd[cmd.index('--out')+1])
                def poll(self):
                    live.remove(self.uid)
                    (self.out/'report').mkdir(parents=True)
                    (self.out/'report'/'REPORT.md').touch()
                    (self.out/'complete.json').touch()
                    return 0
            with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0,1'}), \
                 patch.object(run,'query',side_effect=fake_query), \
                 patch.object(run,'reserve',return_value={'GPU-AAAA':os.open(td,os.O_RDONLY),'GPU-BBBB':os.open(td,os.O_RDONLY)}), \
                 patch.object(run.subprocess,'Popen',side_effect=Proc), patch.object(run.time,'sleep'),patch('builtins.print'):
                run.supervise(args,0)
            self.assertEqual(order,[('J1','GPU-AAAA',1),('J2','GPU-BBBB',2),('Vmatch','GPU-AAAA',1)])
            self.assertTrue(all(v['state']=='complete' for v in run.load(root/'tasks.json').values()))
            self.assertEqual(run.load(root/'j_job.json')['bindings']['Vmatch'],'GPU-AAAA')

    def test_smoke_no_gpu_no_project(self):
        a=run.parse(['smoke','--out','example'])
        self.assertEqual(a.arms,['J1','J2','Vmatch'])
        self.assertIn('--demo',run.command(a,'Vmatch'))
        self.assertEqual(run.env_for('',None)['CUDA_VISIBLE_DEVICES'],'')
        with TemporaryDirectory() as td:
            a.out=Path(td)
            (a.out/'prior_job').touch()
            with self.assertRaises(ValueError):
                run.supervise(a,0)
