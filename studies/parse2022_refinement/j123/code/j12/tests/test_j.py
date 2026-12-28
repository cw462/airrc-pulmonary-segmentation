import csv,shutil,zipfile
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import numpy as np
import torch

from jrun import worker,report
from jrun.model import ARMS,Study
from jrun.edit import decision
from jrun.loss import rank_loss, branch_loss, strata
from jrun.toy_ves import ToyVes
from jrun.data import reference,transform_paths
from jrun.regions import transitions
from jrun.common import check_split,write,table
from compare import compare

class Algorithm(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2026)

    def test_conditional_sign_threshold_and_support(self):
        b=torch.tensor([-.5,-.5,.5,.5,0.]).reshape(1,1,1,1,5)
        sup=torch.tensor([0.,1.,1.,1.,1.]).reshape_as(b)
        q=torch.cat((torch.full_like(b,.55),torch.full_like(b,.65),
                     torch.tensor([.8,.8,.1,.9,.1]).reshape_as(b)),1)
        d=decision(b,torch.logit(q),sup).flatten()
        self.assertTrue(d[0]==0 and d[1]>0 and d[2]<0 and d[3]==0 and d[4]>0)

    def test_arc_edge_credit_and_flip(self):
        class Site:
            def skeleton_coordinates(self,gt): return np.argwhere(gt)
            def extract_reference_branches(self,pts,*_):
                return dict(coords_zyx=pts,branches=[dict(edges=[(0,1),(1,2)],length_mm=2.4,
                          edge_lengths_mm=[.8,1.6],branch_id=1,exclusion_reason='')])
            def branch_coverages(self,g,m): return None,[dict(coverage=2/3,branch_id=1)]
        y=np.zeros((6,6,6),bool)
        y[2,2,[0,1,3]]=True
        m=y.copy();m[2,2,3]=False
        info=reference(Site(),y,m)
        np.testing.assert_allclose(info['coeff'],[1/6,.5,1/3])
        v=np.ones((3,)*3,bool)
        _,pts,arc=transform_paths(info,np.array([1,1,1]),3,np.array([False,False,True]),v)
        np.testing.assert_array_equal(pts,[[1,1,2],[1,1,0]])
        np.testing.assert_allclose(arc[2],[.5,1/3])
        l,_,_=branch_loss(torch.ones((3,)*3),arc)
        self.assertEqual(float(l),0.)

    def test_path_saturated_and_safe(self):
        arc=(np.array([[0,0,0]]),[0],[.1],[1],[.85])
        z=torch.tensor([[[-40.]]],requires_grad=True)
        l,d,n=branch_loss(z,arc)
        self.assertAlmostEqual(l.item(),.07+.15*.1*40.5,places=5)
        self.assertTrue(d==1 and n==1)
        l.backward()
        self.assertLess(z.grad.item(),-.014)
        self.assertEqual(branch_loss(z.detach().neg(),arc)[0].item(),0.)
        self.assertEqual(branch_loss(z,(*arc[:-1],[.5]))[0].item(),0.)
        self.assertEqual(branch_loss(z,([],[],[],[],[]))[0].item(),0.)

    def test_rank_no_wrap(self):
        z=torch.zeros((1,1,12,12,12),requires_grad=True)
        y=torch.zeros_like(z,dtype=torch.bool); v=~y
        self.assertEqual(rank_loss(z,y,v)[0].item(),0.)
        y[:,:,5,5,5]=True
        a,b=strata(y,v)
        self.assertTrue(a[0,0,5,5,7] and b[0,0,6,5,7] and not b[0,0,0,5,5])
        l=rank_loss(z,y,v)[0]; l.backward()
        self.assertLess(float(z.grad[y].sum()),0.)
        self.assertGreater(float(z.grad[~y].sum()),0.)
        self.assertAlmostEqual(z.grad.sum().item(),0.,places=6)

    def test_freezing_identity(self):
        x=torch.randn(1,1,32,32,32)
        for a in ARMS:
            m=Study(ToyVes((8,16,24,32,32,32)),a)
            self.assertFalse(any(p.requires_grad for p in m.core.parameters()))
            self.assertFalse(any(p.requires_grad for p in m._stages()[0].parameters()))
            self.assertIn('v_deep',[g['name'] for g in m.groups()])
            m.eval(); m.deep_supervision=False;m.core.decoder.deep_supervision=False
            with torch.no_grad(): torch.testing.assert_close(m(x),m.core(x),atol=0,rtol=0)

    def test_resume_compare_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root=Path(tmp)
            def run(a,key,interrupt):
                worker.run(Namespace(demo=True,out=root/key,arm=a,interrupt=interrupt))
            with self.assertRaises(InterruptedError): run('J1','J1',True)
            run('J1','J1',False);run('J1','fresh',False);run('Vmatch','Vmatch',False)
            def state(k):
                return torch.load(root/k/'student_00002.pt',map_location='cpu',weights_only=True)['student']
            for k,v in state('fresh').items(): self.assertTrue(torch.equal(v,state('J1')[k]),k)
            m=worker.restore_selected(ToyVes((8,16,24,32,32,32)),root/'J1','synthetic-only-2026')
            self.assertFalse(m.training)
            with self.assertRaises(ValueError):
                worker.restore_selected(m.core,root/'J1','not-my-v')
            compare(root,['J1'],True)
            with self.assertRaises(ValueError): compare(root,['J1'],False)
            with self.assertRaises(ValueError): report.generate(root/'J1',False)

    def test_native_report_decomposition_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write(root/'config.json',dict(arm='J2',demo=False))
            y=np.zeros((8,)*3,bool);y[2:6,4,4]=True
            v=y.copy();v[2,4,4]=False;v[0,0,0]=True
            for step in (0,*report.STEPS):
                rows=[]; reg=[]; branch=[]
                u=y if step else v
                for case in report.IDS:
                    m=dict.fromkeys(report.METRICS,1.)
                    m.update(dice=200*(y&u).sum()/(y.sum()+u.sum()),bdr80=100 if step else 50)
                    rows.append(dict(case=case,**m))
                    for r in transitions(y,v,u,(.8,)*3):reg.append(dict(case=case,step=step,**r))
                    branch.append(dict(case=case,n=2,lost=0,gained=1,lost_from_80_to_90=0,lost_from_90_to_100=0))
                table(root/f'val_{step:05d}.csv',rows)
                if step:
                    table(root/f'edit_regions_{step:05d}.csv',reg)
                    table(root/f'branch_flips_{step:05d}.csv',branch)
            report.generate(root)
            with (root/'report/selection.csv').open(encoding='utf-8-sig') as f:
                self.assertEqual(next(csv.DictReader(f))['selected_step'],'2000')
            self.assertTrue((root/'report/branch_summary.csv').is_file())

            # Exercise the production CSV schemas in a temporary fixture, including archive filtering.
            for a in ('J2','Vmatch'):
                loc=root/a; loc.mkdir()
                for pattern in ['val_*.csv','edit_regions_*.csv','branch_flips_*.csv']:
                    for src in root.glob(pattern): shutil.copyfile(src,loc/src.name)
                write(loc/'config.json',dict(arm=a,demo=False,signature=a,teacher_sha256='fixture',seed=2026,
                      protocol_id='native-fixture',batch=2,augmentation='flip',code={},final=10000,
                      local_mm=.8,step_fraction=.5,device='fixture'))
                write(loc/'complete.json',dict(demo=False,final=10000,signature=a))
                write(loc/'selected.json',dict(step=2000))
                write(loc/'params.json',dict(trainable=1,inference=2))
                write(loc/'cache_timing_1.json',dict(seconds=1))
                table(loc/'training.csv',[dict(step=k,seconds=1,peak_MiB=5) for k in range(500,10001,500)])
                for k in (0,*report.STEPS):
                    write(loc/f'timing_{k:05d}.json',dict(seconds=5))
                    write(loc/f'infer_{k}.json',dict(seconds=1,peak_MiB=6))
                report.generate(loc)
            with redirect_stdout(StringIO()): compare(root,['J2'])
            with zipfile.ZipFile(root/'PARSE2022_J_val16.zip') as z:
                self.assertIsNone(z.testzip())
                self.assertIn('comparison/screen.csv',z.namelist())
                self.assertFalse(any(n.endswith(('.pt','.nii.gz','config.json')) for n in z.namelist()))

    def test_split_overlap(self):
        s=[str(i) for i in range(100)]
        self.assertEqual(len(check_split(dict(train=s[:64],val=s[64:80],test=s[80:]))[1]),16)
        with self.assertRaises(ValueError): check_split(dict(train=s[:64],val=s[64:80],test=s[:20]))
