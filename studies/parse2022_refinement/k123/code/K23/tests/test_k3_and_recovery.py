"""End-to-end CPU interface checks. No validation/test downloads."""
import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from k23 import data, worker
from k23.demo import Project
from k23.model import Study
from k23.prototype import prototypes


class SystemChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        worker.seed()
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tmp=Path(d.name)

    def test_prototypes_do_not_mix_patients(self):
        a=torch.randn(2,16,4,4,4)
        w=torch.randn(2,4,4,4,4)
        m=torch.rand(2,1,4,4,4)
        first=prototypes(a,w,m)
        a[1].mul_(22.)
        w[1].zero_()
        second=prototypes(a,w,m)
        self.assertTrue(torch.equal(first[0],second[0]))
        self.assertFalse(torch.equal(first[1],second[1]))
        self.assertEqual(prototypes(a,w,m*0).count_nonzero(),0)

    def test_frozen_competition_and_empty_anchors(self):
        project=Project(SimpleNamespace(arm='K3',out=self.tmp))
        net=Study(project.core,'K3')
        core_before={k:p.clone() for k,p in net.core.state_dict().items()}
        x=project.x
        self.assertFalse(net.core.training)
        self.assertTrue(net.branch.training)
        with torch.no_grad():
            base=net.core(x)
            y0,aux=net(x,True)
            self.assertTrue(torch.equal(y0,base))
            self.assertTrue((aux['ok']==1).all())
            net.branch.write.bias.fill_(20)
            y,a=net(x,True)
            self.assertGreater(a['delta'].max(),0.)
            self.assertLessEqual(a['delta'].max(),3.5)
            outside=a['near'].expand_as(base)==0
            self.assertTrue(outside.any())
            self.assertTrue(torch.equal(y[outside],base[outside]))
            for z in (-4.,4.):
                blank=torch.full_like(x,z)
                yb,aux=net(blank,True)
                self.assertTrue((aux['ok']==0).all())
                self.assertTrue(torch.equal(yb,net.core(blank)))
            self.assertTrue(all(not b._forward_hooks for b in net.decoder.decoder_blocks))
        for k,v in net.core.state_dict().items():
            self.assertTrue(torch.equal(v,core_before[k]))

    def test_crop_skeleton_alignment_including_pad_and_flip(self):
        y=np.zeros((12,20,18),np.float32)
        y[2:10,3,5]=1
        x=y*2
        info=dict(shape=x.shape,points=np.argwhere(y),fg=np.argwhere(y))
        for i in range(12):
            ct,mask,(valid,axis)=data.sample(x,y,info,np.random.default_rng(i),True,side=16)
            self.assertTrue(torch.equal(ct>0,mask.bool()))
            self.assertTrue(torch.equal(axis,mask.bool()))
            self.assertTrue((~valid).any())
            self.assertFalse((axis&~valid).any())

    def test_crash_recovery_exact_and_compact(self):
        for arm in ('K2','K3'):
            a=SimpleNamespace(arm=arm,demo=True,out=self.tmp/arm,interrupt=True)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(InterruptedError):
                    worker.run(a)
                a.interrupt=False
                worker.run(a)
                stored=torch.load(a.out/'student_00002.pt',map_location='cpu',weights_only=True)
                current=worker.restore_selected(Project(a).core,a.out,Project.vsha)
                self.assertEqual(current.arm,arm)
                for n,v in current.compact().items():
                    self.assertTrue(torch.equal(v,stored['student'][n]))
                with self.assertRaises(ValueError):
                    worker.restore_selected(Project(a).core,a.out,'bad teacher')
                with zipfile.ZipFile(a.out/'SYNTHETIC_ONLY.zip') as z:
                    self.assertIsNone(z.testzip())
                    self.assertFalse(any(x.endswith(('.pt','.npz','.nii.gz')) for x in z.namelist()))
                a.out=self.tmp/(arm+'-uninterrupted')
                worker.run(a)
                other=torch.load(a.out/'student_00002.pt',map_location='cpu',weights_only=True)
            self.assertEqual(stored['signature'],other['signature'])
            for n,t in stored['student'].items():
                self.assertTrue(torch.equal(t,other['student'][n]),(arm,n))
            grad=json.loads((a.out/'gradients_00001.json').read_text())
            self.assertGreater(grad['write.weight'],0.)
            self.assertGreater(grad['assign.weight' if arm=='K3' else 'risk.weight'],0.)


if __name__=='__main__':
    unittest.main()
