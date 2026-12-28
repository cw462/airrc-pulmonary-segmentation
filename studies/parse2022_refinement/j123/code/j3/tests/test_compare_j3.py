"""Local synthetic fixtures for compatibility and rejection tests. No CUDA or study data."""
import unittest
import tempfile
import zipfile
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import compare_j3 as ej
from jrun import report
from jrun.common import schedule,table,write,signature


def fixture(path,arm,demo=True,legacy=False,mode=''):
    path.mkdir()
    steps=schedule(demo)
    test=arm=='J3'
    code=ej.LEGACY.copy() if legacy else ej.current_code()
    if mode=='worker': code['worker.py']='unrecognized'
    gpu='simulated-card-'+arm
    protocol='fixture-a' if mode!='protocol' else 'fixture-b'
    conf=dict(arm=arm,seed=2026,batch=2,local_mm=.8,step_fraction=.5,augmentation='paired_flip_gain_v1',
              teacher_sha256='fixture',source=signature((gpu,protocol)),demo=demo,final=steps[-1],
              protocol_id=protocol,code=code)
    tag=signature(conf)
    write(path/'config.json',dict(**conf,device='GPU2' if mode=='card' else 'fixture',gpu_uuid=gpu,signature=tag))
    write(path/'complete.json',dict(signature=tag,demo=demo,final=steps[-1]))
    write(path/'selected.json',dict(arm=arm,teacher_sha256='fixture',signature=tag,demo=demo,
                                    step=steps[0] if test else steps[-1]))
    write(path/'identity.json',dict(teacher='fixture',cases=16,deterministic=True,different_voxels=0,device=gpu))
    write(path/'params.json',dict(trainable=10,inference=100,exclude='FAKE_LOCAL_NAME'))
    write(path/'cache_timing_1.json',dict(n=64,seconds=1))
    block=1 if demo else 500
    table(path/'training.csv',[dict(step=i,seconds=2 if test else 1,peak_MiB=10)
                               for i in range(block,steps[-1]+1,block)])
    for s in (0,*steps):
        vals=[]
        for i,c in enumerate(report.IDS):
            rec=dict.fromkeys(report.METRICS,1.)
            rec.update(case=c,bdr80=81,dice=87+i*.01,hd95=3.2)
            if s:
                rec['dice']+=1.2 if test else s/steps[-1]*.5
            elif mode=='baseline' and i==1:
                rec['dice']+=.01
            vals.append(rec)
        table(path/f'val_{s:05d}.csv',vals)
        write(path/f'timing_{s:05d}.json',dict(seconds=2))
        write(path/f'infer_{s}.json',dict(seconds=1,peak_MiB=10,n=16))


class Comparison(unittest.TestCase):
    def test_old_and_new_protocol_and_archives(self):
        for demo,legacy in ((True,False),(False,True)):
            with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                base=Path(tmp)
                j,c,o=base/'new/J3',base/'old/Vmatch',base/'results'
                j.parent.mkdir();c.parent.mkdir()
                fixture(j,'J3',demo)
                fixture(c,'Vmatch',demo,legacy)
                tab=ej.compare(j,c,o,demo)
                self.assertEqual(tab['action'],'synthetic' if demo else 'confirm')
                self.assertAlmostEqual(tab['d_dice_ctrl_best'],.7)
                self.assertGreater(tab['d_dice_ctrl_same'],tab['d_dice_ctrl_best'])
                r=ej.rows(o/'paired.csv')
                self.assertEqual({x['contrast'] for x in r},{'fixed','selected','own_best','same_step','time_cap'})
                with zipfile.ZipFile(o/('SYNTHETIC_ONLY.zip' if demo else 'PARSE2022_J3_val16.zip')) as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(set(z.namelist()),{'cost.csv','screen.csv','protocol.json','patients.csv','paired.csv'})
                    self.assertNotIn(b'FAKE_LOCAL_NAME',z.read('cost.csv'))
                with self.assertRaises(ValueError): ej.compare(j,c,o,not demo)

    def test_incompatible_data_is_rejected(self):
        for mode in ('card','worker','baseline','protocol'):
            with tempfile.TemporaryDirectory() as tmp:
                j,c,o=[Path(tmp)/s for s in ('J3','Vmatch','summary')]
                fixture(j,'J3')
                fixture(c,'Vmatch',legacy=True,mode=mode)
                with self.assertRaises(ValueError): ej.compare(j,c,o,True)
                self.assertFalse(o.exists())
