"""Temporary synthetic validation files. No real metrics, scans, weights or test cases."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
import zipfile

import compare as evaluate
from k23 import report
from k23.common import schedule, signature, table, write


def fixture(path, arm, demo=False, legacy=False, mode='', offline=3.):
    path.mkdir()
    steps=schedule(demo)
    candidate=arm!='Vmatch'
    code=evaluate.current_code() if candidate else dict(evaluate.LEGACY if legacy else evaluate.J3)
    if mode=='worker':
        code['worker.py']='unrecognized'
    gpu='simulated-card-'+arm
    protocol='fixture-a' if mode!='protocol' else 'fixture-b'
    aug='native_surface_v1' if arm=='K2' else 'paired_flip_gain_v1'
    teacher='fake' if mode!='teacher' else 'different'
    conf=dict(arm=arm,seed=2026,batch=2,local_mm=.8,step_fraction=.5,
              augmentation='wrong' if mode=='augmentation' else aug, teacher_sha256=teacher,
              source=signature((gpu,protocol)),demo=demo,final=steps[-1],protocol_id=protocol,code=code)
    tag=signature(conf)
    write(path/'config.json',dict(**conf,device='GPU2' if mode=='card' else 'fixture',gpu_uuid=gpu,signature=tag))
    write(path/'complete.json',dict(signature=tag if mode!='signature' else 'other',demo=demo,final=steps[-1]))
    write(path/'selected.json',dict(arm=arm,teacher_sha256=teacher,signature=tag,demo=demo,
                                    step=steps[0] if candidate or mode=='selection' else steps[-1]))
    write(path/'identity.json',dict(teacher=teacher,cases=16,deterministic=True,
                                    different_voxels=int(mode=='identity'),device=gpu))
    write(path/'params.json',dict(trainable=10,inference=100,exclude='FAKE_LOCAL_NAME'))
    write(path/'cache_timing_1.json',dict(n=64,seconds=1))
    if arm=='K2':
        write(path/'teacher_cost.json',dict(n=64,seconds=offline))
    block=1 if demo else 500
    table(path/'training.csv',[dict(step=i,seconds=2 if candidate else 1,peak_MiB=10)
                               for i in range(block,steps[-1]+1,block)])
    for s in (0,*steps):
        vals=[]
        increase=1.2 if candidate else s/steps[-1]*.5
        for i,c in enumerate(report.IDS):
            rec=dict.fromkeys(report.METRICS,1.)
            rec.update(case=c,bdr80=81,dice=87+i*.01,hd95=3.2)
            if s:
                rec['dice']+=increase
            elif mode=='baseline' and i==1:
                rec['dice']+=.01
            vals.append(rec)
        # CSV order is incidental. Always pair on case identifier.
        table(path/f'val_{s:05d}.csv',vals[::-1] if candidate and s else vals)
        write(path/f'timing_{s:05d}.json',dict(seconds=2))
        write(path/f'infer_{s}.json',dict(seconds=1,peak_MiB=10,n=16))
        if s and not demo:
            table(path/f'edit_regions_{s:05d}.csv',
                  [dict(case=c,step=s,region=r,fix_fn=2,new_fp=1,fix_fp=2,new_fn=1,
                        dice_contribution_pp=increase/2) for c in report.IDS
                   for r in ('within_1p6mm','beyond_1p6mm')])
            table(path/f'branch_flips_{s:05d}.csv',
                  [dict(case=c,step=s,n=100,lost=1,gained=1,lost_from_80_to_90=1,
                        lost_from_90_to_100=0) for c in report.IDS])


class ReportTests(unittest.TestCase):
    def test_selected_round_and_decomposition(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'K2'
            fixture(folder,'K2')
            path=report.generate(folder)
            self.assertIn('K2',path.read_text(encoding='utf-8'))
            self.assertNotIn('{ARM}',path.read_text(encoding='utf-8'))
            sel=evaluate.rows(path.parent/'selection.csv')[0]
            self.assertEqual(sel['selected_step'],'2000')
            self.assertEqual(sel['status'],'target')
            self.assertEqual(sel['fixed_final_step'],'10000')
            self.assertEqual(len(evaluate.rows(path.parent/'regions.csv')),10)
            self.assertEqual(len(evaluate.rows(path.parent/'branch_summary.csv')),5)
            cases=evaluate.rows(path.parent/'case_deltas.csv')
            self.assertEqual(len(cases),16*5*12)
            self.assertTrue(all(abs(float(row['delta'])-1.2)<1e-9 for row in cases if row['metric']=='dice'))
            # The group mean still agrees after these opposing errors.
            p=folder/'branch_flips_02000.csv'
            flips=evaluate.rows(p)
            flips[1]['gained']=0
            flips[2]['gained']=2
            table(p,flips)
            with self.assertRaisesRegex(ValueError,'bdr80'):
                report.generate(folder)

    def test_missing_no_fallback_and_invalid_patient(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'K3'
            fixture(folder,'K3',demo=True)
            final=folder/'val_00002.csv'
            vals=evaluate.rows(final)
            final.unlink()
            dest=report.generate(folder,True).parent
            sel=evaluate.rows(dest/'selection.csv')[0]
            self.assertEqual(sel['selected_step'],'')
            self.assertEqual(sel['status'],'incomplete')
            # Equal mean Dice in round 2 with better BDR80 must not override round 1.
            for row in vals:
                row['bdr80']=85
            table(final,vals)
            report.generate(folder,True)
            self.assertEqual(evaluate.rows(dest/'selection.csv')[0]['selected_step'],'1')
            vals[0]['case']=vals[1]['case']
            table(final,vals)
            with self.assertRaises(ValueError):
                report.generate(folder,True)

    def test_old_and_new_protocol_and_archives(self):
        for arm,demo,legacy in (('K2',False,True),('K3',False,False),('K3',True,True)):
            with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                j,c,o=[Path(tmp)/s for s in (arm,'Vmatch','summary')]
                fixture(j,arm,demo)
                fixture(c,'Vmatch',demo,legacy)
                tab=evaluate.compare(j,c,o,demo)
                self.assertEqual(tab['action'],'synthetic' if demo else 'confirm')
                self.assertAlmostEqual(tab['d_dice_ctrl_best'],.7)
                self.assertGreater(tab['d_dice_ctrl_same'],tab['d_dice_ctrl_best'])
                r=evaluate.rows(o/'paired.csv')
                self.assertEqual({x['contrast'] for x in r},{'fixed','selected','own_best','same_step','time_cap'})
                protocol=evaluate.load(o/'protocol.json')
                self.assertEqual(protocol['sampling_matched'],arm=='K3')
                if arm=='K2':
                    self.assertEqual(protocol['times']['K2']['10000'],44)
                    self.assertEqual(protocol['last_under_cap']['K2'],4000)
                with zipfile.ZipFile(o/('SYNTHETIC_ONLY.zip' if demo else f'PARSE2022_{arm}_val16.zip')) as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(set(z.namelist()),{'cost.csv','screen.csv','protocol.json','patients.csv',
                                                         'COMPARE.md','paired.csv'})
                    self.assertNotIn(b'FAKE_LOCAL_NAME',z.read('cost.csv'))
                with self.assertRaises(ValueError):
                    evaluate.compare(j,c,o,not demo)

    def test_unknown_time_excludes_timed_claim(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            j,c,o=[Path(tmp)/s for s in ('K2','Vmatch','summary')]
            fixture(j,'K2',offline=None)
            fixture(c,'Vmatch')
            evaluate.compare(j,c,o)
            self.assertFalse(evaluate.load(o/'protocol.json')['time_cap_evaluable'])
            self.assertNotIn('time_cap',{row['contrast'] for row in evaluate.rows(o/'paired.csv')})
            self.assertEqual(evaluate.rows(o/'cost.csv')[0]['teacher_s'],'unknown')

    def test_incompatible_data_is_rejected(self):
        for mode in ('card','worker','baseline','protocol','teacher','signature','identity','selection','augmentation'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                j,c,o=[Path(tmp)/s for s in ('K3','Vmatch','summary')]
                fixture(j,'K3')
                fixture(c,'Vmatch',legacy=True,mode=mode)
                with self.assertRaises(ValueError):
                    evaluate.compare(j,c,o)
                self.assertFalse(o.exists())
