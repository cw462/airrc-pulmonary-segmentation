"""Data-free regression tests. All scores and metadata below are invented fixtures."""
import csv
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import compare_k1 as ej
from krun import report
from krun.common import schedule, table, write, signature


def fixture(path,arm='K1',control_source='J3',teacher_seconds=1.,mode=''):
    path.mkdir()
    steps=schedule(False)
    candidate=arm=='K1'
    code=ej.current_code() if candidate else (ej.J3_CONTROL.copy() if control_source=='J3' else ej.LEGACY.copy())
    if mode=='worker':
        code['worker.py']='unrecognized'
    gpu='simulated-card-'+arm
    protocol='fixture-a' if mode!='protocol' else 'fixture-b'
    conf=dict(arm=arm,seed=2026,batch=2,local_mm=.8,step_fraction=.5,augmentation='paired_flip_gain_v1',
              teacher_sha256='fixture',source=signature((gpu,protocol)),demo=False,final=steps[-1],
              protocol_id=protocol,code=code)
    if candidate:
        conf['cache_id']='test-only'
        write(path/'teacher_cost.json',dict(seconds=teacher_seconds))
    tag=signature(conf)
    write(path/'config.json',dict(**conf,device='GPU2' if mode=='card' else 'fixture',gpu_uuid=gpu,signature=tag))
    write(path/'complete.json',dict(signature=tag,demo=False,final=steps[-1]))
    write(path/'selected.json',dict(arm=arm,teacher_sha256='fixture',signature=tag,demo=False,
                                    step=steps[0] if candidate else steps[-1]))
    write(path/'identity.json',dict(teacher='fixture',cases=16,deterministic=True,different_voxels=0,device=gpu))
    write(path/'params.json',dict(trainable=10,inference=100,exclude='FAKE_LOCAL_NAME'))
    write(path/'cache_timing_1.json',dict(n=64,seconds=1))
    table(path/'training.csv',[dict(step=i,seconds=2 if candidate else 1,peak_MiB=10)
                               for i in range(500,steps[-1]+1,500)])
    for s in (0,*steps):
        vals=[]
        for i,c in enumerate(report.IDS):
            rec=dict.fromkeys(report.METRICS,1.)
            rec.update(case=c,bdr80=81,dice=87+i*.01,hd95=3.2)
            if s:
                rec['dice']+=1.2 if candidate else s/steps[-1]*.5
            elif mode=='baseline' and i==1:
                rec['dice']+=.01
            vals.append(rec)
        table(path/f'val_{s:05d}.csv',vals)
        write(path/f'timing_{s:05d}.json',dict(seconds=2))
        write(path/f'infer_{s}.json',dict(seconds=1,peak_MiB=10,n=16))
        if not s or not candidate:
            continue
        table(path/f'edit_regions_{s:05d}.csv',[
            dict(case=c,step=s,region=reg,fix_fn=5,new_fp=1,fix_fp=2,new_fn=2,
                 dice_contribution_pp=.6)
            for c in report.IDS for reg in ('within_1p6mm','beyond_1p6mm')])
        table(path/f'branch_flips_{s:05d}.csv',[
            dict(case=c,step=s,n=800,gained=1,lost=1,lost_from_80_to_90=0,lost_from_90_to_100=1)
            for c in report.IDS])
        table(path/f'actions_{s:05d}.csv',[
            dict(case=c,n_add=6,n_drop=5,allow_add=2,allow_drop=3,added_vox=12,deleted_vox=8)
            for c in report.IDS])


class Comparison(unittest.TestCase):
    def test_frozen_vmatch_sources_and_cost(self):
        for source,teacher_s,cap in [('J3',1.,True),('J_v1',None,False),('J3',100.,False)]:
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                j,c,o=[Path(tmp)/s for s in ('K1','Vmatch','summary')]
                fixture(j,teacher_seconds=teacher_s)
                fixture(c,'Vmatch',control_source=source)
                screen=ej.compare(j,c,o)
                self.assertEqual(screen['action'],'confirm')
                self.assertAlmostEqual(screen['d_dice_ctrl_best'],.7)
                self.assertGreater(screen['d_dice_ctrl_same'],screen['d_dice_ctrl_best'])
                self.assertEqual(screen['step'],2000)
                protocol=ej.load(o/'protocol.json')
                self.assertEqual(protocol['time_cap_evaluable'],cap)
                self.assertEqual(protocol['control_code'],source)
                self.assertEqual(protocol['train_plus_cache_cap_s'] is None,teacher_s is None)
                if cap:
                    self.assertEqual(protocol['times']['K1']['2000'],10.)
                records=ej.rows(o/'paired.csv')
                self.assertEqual(any(x['contrast']=='time_cap' for x in records),cap)
                self.assertEqual({x['arm'] for x in records},{'K1','Vmatch'})
                with zipfile.ZipFile(o/'PARSE2022_K1_val16.zip') as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(set(z.namelist()),{'cost.csv','screen.csv','protocol.json','patients.csv','paired.csv'})
                    self.assertNotIn(b'FAKE_LOCAL_NAME',z.read('cost.csv'))

    def test_unmatched_comparisons_rejected(self):
        for mode in ('card','worker','baseline','protocol','tag','incomplete','teacher_seconds'):
            with tempfile.TemporaryDirectory() as tmp:
                j,c,o=[Path(tmp)/s for s in ('K1','Vmatch','summary')]
                fixture(j,teacher_seconds=-1 if mode=='teacher_seconds' else 1)
                fixture(c,'Vmatch',mode=mode)
                if mode=='tag':
                    done=ej.load(c/'complete.json')
                    done['signature']='wrong'
                    write(c/'complete.json',done)
                if mode=='incomplete':
                    (c/'val_04000.csv').unlink()
                with self.assertRaises((ValueError,FileNotFoundError)):
                    ej.compare(j,c,o)
                self.assertFalse(o.exists())


class Reports(unittest.TestCase):
    def test_table_and_early_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            j=Path(tmp)/'K1'
            fixture(j)
            md=report.generate(j)
            self.assertIn('K1 单种子验证',md.read_text(encoding='utf-8'))
            choice=ej.rows(md.parent/'selection.csv')[0]
            self.assertEqual(choice['status'],'target')
            self.assertEqual(choice['selected_step'],'2000')
            self.assertEqual(choice['fixed_final_step'],'10000')
            self.assertEqual(len(ej.rows(md.parent/'case_deltas.csv')),16*5*12)
            self.assertEqual(len(ej.rows(md.parent/'paired.csv')),5*12)
            self.assertEqual(int(ej.rows(md.parent/'actions_summary.csv')[0]['added_vox']),16*12)
            self.assertEqual(len(ej.rows(md.parent/'regions.csv')),10)
            # The maximum Dice round loses BDR80. No fallback to another round.
            r=ej.rows(j/'val_02000.csv')
            b=ej.rows(j/'branch_flips_02000.csv')
            r[0]['bdr80']=80.875
            b[0]['gained']=0
            table(j/'val_02000.csv',r)
            table(j/'branch_flips_02000.csv',b)
            report.generate(j)
            choice=ej.rows(md.parent/'selection.csv')[0]
            self.assertEqual(choice['selected_step'],'2000')
            self.assertEqual(choice['status'],'stop')
            (j/'val_06000.csv').unlink()
            report.generate(j)
            choice=ej.rows(md.parent/'selection.csv')[0]
            self.assertEqual(choice['status'],'incomplete')
            self.assertEqual(choice['selected_step'],'')

    def test_bad_closure_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            j=Path(tmp)/'K1'
            fixture(j)
            for file,key in (('val','case'),('edit_regions','dice_contribution_pp'),
                             ('branch_flips','gained'),('actions','deleted_vox')):
                path=j/(file+'_02000.csv')
                old=path.read_bytes()
                rows=ej.rows(path)
                rows[0][key]='V02' if key=='case' else '10'
                table(path,rows)
                with self.assertRaises(ValueError):
                    report.generate(j)
                path.write_bytes(old)
