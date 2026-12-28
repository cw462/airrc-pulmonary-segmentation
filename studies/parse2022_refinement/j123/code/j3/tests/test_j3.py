import contextlib,copy,io,os,tempfile,unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np

import run
from jrun.backbone import prefix_affine,line_states,DualRangeSSM,probe_backbone
from jrun.model import Study,optimizer_for
from jrun.loss import refine_loss
from jrun.toy_ves import ToyVes
from jrun import worker
from jrun.common import check_split

class Scan(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(712)

    def test_parallel_equals_serial_with_gradients(self):
        for n in [1,2,3,8,11,16,32]:
            a=torch.rand(2,1,n,dtype=torch.double); a[...,0]=0.; a.requires_grad_()
            v=torch.randn(2,7,n,dtype=torch.double,requires_grad=True)
            init=torch.zeros_like(v[...,0])
            gold=[]
            for i in range(n):
                init=a[...,i]*init+(1.-a[...,i])*v[...,i]
                gold.append(init)
            gold=torch.stack(gold,-1)
            fast=prefix_affine(a,v)
            torch.testing.assert_close(fast,gold,atol=1e-11,rtol=1e-11)
            for g,h in zip(torch.autograd.grad(gold.square().sum(),(v,a)),
                           torch.autograd.grad(fast.square().sum(),(v,a))):
                torch.testing.assert_close(g,h,atol=1e-10,rtol=1e-10)

    def test_physical_decay_no_wrap(self):
        x=torch.zeros(1,1,1,2,12);x[0,0,0,0,0]=1.
        def run_line(key,voxel):
            return line_states(x,key,torch.ones_like(x),4,voxel)[1]
        hi=run_line(torch.zeros_like(x),3.2)
        lo=run_line(torch.zeros_like(x),6.4)
        self.assertEqual(hi[...,1,:].count_nonzero(),0)
        self.assertAlmostEqual(float(hi[0,0,0,0,4]),float(lo[0,0,0,0,2]),places=6)
        self.assertAlmostEqual(float(hi[0,0,0,0,-1]),.5*np.exp(-3.2*11/25.6),places=6)
        key=torch.ones_like(x);key[...,:5]=-1
        edge=run_line(key,3.2)
        self.assertLess(edge[0,0,0,0,-1],hi[0,0,0,0,-1])

    def test_reflections_and_constant(self):
        layer=DualRangeSSM(8,4)
        torch.nn.init.normal_(layer.write.weight,std=.1)
        x=torch.randn(1,8,3,5,8)
        for axis in (2,3,4):
            torch.testing.assert_close(layer(x.flip(axis)).flip(axis),layer(x),atol=2e-6,rtol=2e-6)
        const=x[:,:,:1,:1,:1].expand_as(x)
        torch.testing.assert_close(layer(const),const,atol=2e-6,rtol=2e-6)
        self.assertTrue(((layer(x)-x).abs()<=.15*x.square().mean(1,keepdim=True).sqrt()+1.e-6).all())

    def test_silence_and_activation(self):
        for stride in (4,8):
            layer=DualRangeSSM(12,stride)
            x=torch.randn(2,12,7,8,5)
            target=torch.randn_like(x)
            y=layer(x); self.assertTrue(torch.equal(y,x))
            ((y-target)**2).mean().backward()
            self.assertTrue(layer.write.weight.grad.abs().max()>0.)
            self.assertEqual(layer.encode.weight.grad.abs().max(),0.)
            with torch.no_grad(): layer.write.weight.sub_(.002*layer.write.weight.grad.sign())
            layer.zero_grad(set_to_none=True)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                z=layer(x.bfloat16())
            z.float().square().mean().backward()
            self.assertTrue(torch.isfinite(z).all())
            self.assertGreater(layer.encode.weight.grad.abs().max().item(),0.)

    def test_initial_five_outputs_and_freezing(self):
        model=Study(ToyVes(),'J3')
        x=torch.randn(2,1,32,32,32)
        model.eval()
        with torch.no_grad():
            y=model(x);ref=model.core(x)
            self.assertEqual(len(y),5)
            for a,b in zip(y,ref): self.assertTrue(torch.equal(a,b))
        self.assertFalse(any(p.requires_grad for p in model.core.parameters()))
        self.assertFalse(any(p.requires_grad for p in model._stages()[2].original.parameters()))
        self.assertTrue(all(p.requires_grad for p in model._stages()[3].original.parameters()))
        self.assertEqual([g['name'] for g in model.groups()],['ssm','v_deep','v_tail'])
        probe=probe_backbone(model,x[:1])
        self.assertTrue(all(v['rms_transfer'][-1]>0 for v in probe['sites'].values()))
        self.assertTrue(all(not m._forward_hooks for m in model.student.modules()))

    def test_new_state_changes_bottleneck_input(self):
        m=Study(ToyVes(),'J3').eval()
        x=torch.randn(1,1,32,32,32)
        with torch.no_grad():
            ref=m.core.encoder(x)
            m.recurrent_layers()[0].write.weight.normal_(std=.1)
            actual=m.student.encoder(x)
            self.assertTrue(torch.equal(actual[1],ref[1]))
            for k in (2,3,4): self.assertFalse(torch.equal(actual[k],ref[k]))

    def test_training_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for name,stop in [('J3',True),('J3',False),('fresh',False)]:
                args=Namespace(demo=True,out=Path(tmp)/name,arm='J3',interrupt=stop)
                if stop:
                    with self.assertRaises(InterruptedError): worker.run(args)
                else: worker.run(args)
            def state(name):
                return torch.load(Path(tmp)/name/'student_00002.pt',map_location='cpu',weights_only=True)['student']
            for k,v in state('J3').items(): self.assertTrue(torch.equal(v,state('fresh')[k]),k)
            worker.seed()
            m=worker.restore_selected(ToyVes(),Path(tmp)/'J3','synthetic-only-2026')
            self.assertFalse(m.training)
            for k,v in m.compact().items(): self.assertTrue(torch.equal(v,state('fresh')[k]))
            with self.assertRaises(ValueError): worker.restore_selected(ToyVes(),Path(tmp)/'J3','wrong')

    def test_validity_and_equal_loss(self):
        x=torch.randn(2,2,8,8,8)
        gt=torch.randint(2,(2,1,8,8,8))
        valid=np.ones((8,8,8),bool);valid[0]=False
        def calc(z,arm):
            return refine_loss(z,dict(arm=arm),gt,[(valid,None,None)]*2,1)
        a=calc(x,'J3')
        x[:,:,0]=500
        b=calc(x,'Vmatch')
        self.assertEqual(a[0],b[0])
        self.assertEqual(b[1],0.)
        self.assertEqual([g['name'] for g in Study(ToyVes(),'Vmatch').groups()],['v_deep','v_tail'])

    def test_queue(self):
        with patch.object(run,'reserve',side_effect=[BlockingIOError('busy'),{'card2':1}]) as claim:
            uid,held=run.first_idle(['card1','card2'],0)
            self.assertEqual(uid,'card2')
            self.assertEqual(len(held),1)
            self.assertEqual(claim.call_args_list[1].args[0],['card2'])
        with patch.object(run,'reserve',side_effect=RuntimeError('busy')):
            with self.assertRaises(RuntimeError): run.first_idle(['GPU-A'],0)
        with patch.object(run,'reserve',side_effect=[RuntimeError('busy'),{'card':1}]),patch.object(run.time,'sleep'):
            self.assertEqual(run.first_idle(['card'],1)[0],'card')
        ids=[str(i) for i in range(100)]
        with self.assertRaises(ValueError): check_split(dict(train=ids[:64],val=ids[64:80],test=ids[:20]))

    def test_prior_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(ValueError):
                run.assignments(root,['J3'],['GPU-A'],{'J3':'GPU-B'})
            self.assertEqual(run.assignments(root,['J3'],['GPU-A'],{'J3':'GPU-A'})['J3'],'GPU-A')
