import os
from pathlib import Path
import csv
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
import run as launcher
from i1run import data,worker,report
from i1run.common import table
from i1run.sliding import wide_tile


class TrainTests(unittest.TestCase):
    def test_train_wide_matches_inference_and_outer_is_real(self):
        shape=(35,41,39)
        ct=np.random.default_rng(91).normal(size=shape).astype(np.float32)
        gt=np.zeros(shape,dtype=bool)
        p=np.asarray([[13,15,i] for i in range(3,29)],dtype=int)
        gt[tuple(p.T)]=True
        info=dict(fg=p[12:13],shape=shape,centers=p,path=np.c_[p,np.zeros(len(p),int)],cov=[.83])
        x,w,y,ann=data.sample(ct,gt,info,np.random.default_rng(50),True,16,False)
        self.assertTrue(torch.equal(x,torch.from_numpy(ct[5:21,7:23,7:23])))
        self.assertTrue(torch.equal(w,wide_tile(torch.from_numpy(ct[None]),(5,7,7),(16,)*3)[0]))
        self.assertTrue(y[tuple(ann[0].T)].all())
        self.assertEqual(ann[-1],{0:.83})
        for k in range(5):
            a,b,c,t=data.sample(ct,gt,info,np.random.default_rng(k),True,16)
            self.assertTrue(c[tuple(t[0].T)].all())
            self.assertTrue(torch.allclose(torch.nn.functional.avg_pool3d(a[None,None],2,2)[0,0],
                                           b[4:12,4:12,4:12]))
    def test_no_path_bridge(self):
        p=np.array([[0,0,i] for i in [1,2,3,4,3,2,1]])
        d=dict(centers=p,path=np.c_[p,np.ones(7,int)],cov=[0.,.8])
        _,path,_,_,weights=data.transform_paths(d,np.zeros(3,int),4,np.array([True,False,False]),np.ones((4,)*3,bool))
        self.assertEqual(path[:,3].tolist(),[0,0,0,1,1,1])
        self.assertEqual(weights,{0:.8,1:.8})
        self.assertEqual(data.ordered_indices([[2,3],[1,0],[2,1]]).tolist(),[0,1,2,3])
        self.assertEqual(data.ordered_indices([[2,1],[0,1],[2,0]]).tolist(),[0,1,2,0])
        with self.assertRaises(ValueError):
            data.ordered_indices([[0,1],[1,2],[3,1]])
    def test_reference(self):
        c=np.array([[4,4,k] for k in range(2,7)],int)
        y=np.zeros((8,8,8),bool)
        y[tuple(c.T)]=True
        site=SimpleNamespace(skeleton_coordinates=lambda x:c,
             extract_reference_branches=lambda *args:dict(coords_zyx=c,branches=[
                dict(edges=[(1,2),(0,1),(2,3),(4,3)],branch_id='a',exclusion_reason='')]),
             branch_coverages=lambda g,m:({},[dict(branch_id='a',coverage=.875)]))
        r=data.reference(site,y,y)
        self.assertEqual(r['cov'][0],.875)
        np.testing.assert_array_equal(r['path'][:,:3],c)
    def test_resume_and_selected(self):
        with TemporaryDirectory() as tmp:
            a=Path(tmp)/'a'
            b=Path(tmp)/'b'
            worker.run(SimpleNamespace(demo=True,out=a))
            with self.assertRaises(InterruptedError):
                worker.run(SimpleNamespace(demo=True,out=b,interrupt=True))
            worker.run(SimpleNamespace(demo=True,out=b))
            for k in [1,2]:
                name='student_%05d.pt'%k
                states=[torch.load(root/name,map_location='cpu',weights_only=True)['student'] for root in [a,b]]
                self.assertEqual(states[0].keys(),states[1].keys())
                for key in states[0]:
                    torch.testing.assert_close(states[0][key],states[1][key],atol=0.,rtol=0.)
            from i1run.toy_ves import ToyVes
            with self.assertRaises(ValueError):
                worker.restore_selected(ToyVes(),b,'incorrect')
            net=worker.restore_selected(ToyVes(),b,'synthetic-only-2026')
            self.assertFalse(net.training)
    def test_gpu_locked_or_reserved(self):
        def query(key):
            if key.startswith('compute-apps'):
                return [['GPU-A']]
            return [['0','GPU-A','24000','23998','0'],['1','GPU-B','24000','23800','0'],
                    ['2','GPU-C','24000','23000','0']]
        with patch.object(launcher,'query',side_effect=query),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0,1,2'}):
            self.assertEqual(launcher.candidates('0',[]),[])
            self.assertEqual(launcher.candidates('auto',['GPU-B']),['GPU-C'])
            with self.assertRaises(RuntimeError):
                launcher.reserve('0',[])
        with patch.object(launcher,'query',side_effect=query),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'1'}):
            self.assertEqual(launcher.candidates('2',[]),[])
    def test_selection_is_locked(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for step in [0,*report.STEPS]:
                # Simulated selection conflict. 6000 maximizes Dice but loses one branch in every patient.
                rows=[]
                for case in report.IDS:
                    metrics={k:1. for k in report.METRICS}
                    metrics.update(dice=87 if step==0 else (88.5 if step==6000 else 88.25),
                                   bdr80=79 if step==6000 else 80,hd95=3.)
                    rows.append(dict(case=case,**metrics))
                table(root/('val_%05d.csv'%step),rows)
                if not step:
                    continue
                table(root/('branch_flips_%05d.csv'%step),[dict(case=i,n=100,lost=int(step==6000),gained=0,
                      lost_from_80_to_90=int(step==6000),lost_from_90_to_100=0) for i in report.IDS])
                table(root/('edit_regions_%05d.csv'%step),[dict(case=i,region=r,fix_fn=1,new_fp=0,
                      fix_fp=1,new_fn=0,dice_contribution_pp=(metrics['dice']-87)/2)
                      for i in report.IDS for r in ('within_1p6mm','beyond_1p6mm')])
                out=report.generate(root)
                with (out.parent/'selection.csv').open(encoding='utf-8-sig') as f:
                    item=next(csv.DictReader(f))
                self.assertEqual(item['status'],'stop' if step==10000 else 'incomplete')
            self.assertEqual(item['selected_step'],'6000')
            self.assertEqual(item['target_pass'],'0')
            self.assertTrue((out.parent/'regions.csv').exists())
