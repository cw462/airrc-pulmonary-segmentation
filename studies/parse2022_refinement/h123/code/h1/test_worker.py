"""No real scans. Verify five scales, parameter gradients, AMP-independent restart and reporting."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from h1run.model import H1,Axis,set_lr,optimizer_for
from h1run.toy_ves import ToyVes
from h1run.worker import seed,run,restore_selected
from h1run.project import Project
from h1run.demo import Project as Sim


class Worker(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        seed()

    def test_axis_lines_separate(self):
        for axis in (2,3,4):
            x=torch.randn(2,8,3,4,5)
            c=Axis(8,axis)
            changed=x.clone()
            changed[0,0,0,0,0]+=1
            dv=c(x)-c(changed)
            self.assertEqual(float(dv[1].detach().abs().max()),0.)
            edge=[0,slice(None),0,0,0]
            edge[axis]=-1
            self.assertGreater(float(dv[tuple(edge)].detach().abs().max()),0.)
            outside=next(i for i in [2,3,4] if i!=axis)
            self.assertEqual(float(dv.select(outside,1).detach().abs().max()),0.)

    def test_identity_and_learning(self):
        x=torch.randn(2,1,24,24,32)
        core=ToyVes().eval()
        original=core(x)
        net=H1(core)
        opt=optimizer_for(net)
        self.assertTrue(all(not p.requires_grad for p in core.parameters()))
        for k in range(2):
            set_lr(opt,k+249)
            opt.zero_grad(set_to_none=True)
            seg,aux=net(x,True)
            if not k:
                self.assertEqual(len(seg),5)
                for a,b in zip(seg,original):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
                self.assertEqual([g['lr'] for g in opt.param_groups],[.0002,.000003])
            (seg[0].square().mean()+aux['center_logits'].square().mean()).backward()
            self.assertTrue(all(p.grad is None for p in core.parameters()))
            for mod in (net.ax16.proj[0],net.ax8.proj[0],net.inject16,net.inject8,net.inject4,net.inject2,net.inject1,net.center,net.heads[-1]):
                self.assertGreater(float(mod.weight.grad.abs().max()),0.)
            opt.step()
        net.eval()
        torch.testing.assert_close(net(x)[0],net(x,True)[0][0])
        self.assertFalse(torch.equal(net(x)[0],original[0]))
        for a,b in zip(original,core(x)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        net.decoder.deep_supervision=False
        self.assertEqual(tuple(net(x).shape),(2,2,24,24,32))

    def test_resume(self):
        with TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            full,half=Path(tmp)/'full',Path(tmp)/'half'
            a=SimpleNamespace(out=full,demo=True)
            run(a)
            a.out=half
            a.interrupt=True
            with self.assertRaises(InterruptedError):
                run(a)
            a.interrupt=False
            (half/'val_00001.csv').unlink()  # simulate validation lost before commit
            run(a)
            run(a)  # do not train a completed job again
            def fetch(f):
                return torch.load(f/'student_00002.pt',map_location='cpu',weights_only=True)['student']
            ab,bb=fetch(full),fetch(half)
            self.assertEqual(set(ab),set(bb))
            self.assertFalse(any(k.startswith('core.') for k in ab))
            for k in ab:
                torch.testing.assert_close(ab[k],bb[k],rtol=0,atol=0)
            seed()
            sim=Sim(a)
            with self.assertRaises(ValueError):restore_selected(sim.core,half,'wrong teacher')
            selected=restore_selected(sim.core,half,sim.vsha)
            self.assertTrue(torch.isfinite(selected(sim.x)).all())
            self.assertTrue((half/'report'/'REPORT.md').is_file())
            self.assertTrue(json.loads((half/'selected.json').read_text())['demo'])

    def test_validation_contract(self):
        # Run the production adapter against synthetic masks and the exact 12-key schema.
        with TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            y=np.zeros((20,10,10),np.uint8)
            y[:10]=1
            v=y.copy()
            n,p=min(((i,j) for i in range(840,890) for j in range(960,1040)),
                    key=lambda z:abs(200*z[0]/(1000+z[1])-87.672716))
            v.ravel()[n:1000]=0
            v.ravel()[1000:1000+p-n]=1
            obj=object.__new__(Project)
            root=obj.root=Path(tmp)
            obj.val=['mock_'+str(i) for i in range(16)]
            def read(path):
                a=y if Path(path).parent==root/'labelsVa' else v
                return a[None].astype(float),dict(spacing=(1.,1.,1.),sitk_stuff={'orientation':1})
            def score(pred,gt,sp,k):
                return dict(dice=200*n/(1000+p),hd95=3.42714,bdr80=81.17006,cldice=80.,nsd=80.,tsens=81.,
                       tprec=82.,fp_ml=(p-n)/1000.,fn_ml=(1000-n)/1000.,longest_gap_mm=3.,missed_length_mm=50.,gaps_ge3mm=2)
            obj.site=SimpleNamespace(score_case=score)
            obj.v=SimpleNamespace(PLANS=SimpleNamespace(image_reader_writer_class=lambda:SimpleNamespace(read_seg=read)),
                validate=lambda *args:None,LABELS=root/'labelsVa')
            net=H1(ToyVes())
            self.assertEqual(len(obj.validate(net,0,True)),16)
            self.assertEqual(len(obj.validate(net,2000)),16)
            self.assertEqual(len((root/'edit_regions_02000.csv').read_text().splitlines()),33)

if __name__=='__main__':unittest.main()
