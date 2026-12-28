"""CPU-only I1 structural checks. No patient data, scores or CUDA SGM needed."""
import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from i1run.model import I1, align_wide, optimizer_for, set_lr
from i1run.toy_ves import ToyVes


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(41)
        volume = torch.randn(1,1,32,64,64)
        self.x = volume[:,:,8:24,16:48,16:48].contiguous()
        self.wide = F.avg_pool3d(volume,2,2)
        volume[:,:,:8] += 3.
        self.wide2 = F.avg_pool3d(volume,2,2)
        self.assertTrue(torch.equal(self.x,volume[:,:,8:24,16:48,16:48]))

    def test_geometric_alignment(self):
        # Input is a ramp of true local voxel coordinates across the wide crop.
        # Each pooling stage preserves cell centres. Sample at stride*s for V.
        shapes = self.x.shape[2:]
        axes = [torch.arange(n*2,dtype=torch.float32)-n//2 for n in shapes]
        ramps = torch.stack(torch.meshgrid(*axes,indexing='ij'),0)[None]
        for stride in [4,8]:
            pool = F.avg_pool3d(ramps,stride,stride)
            target = ramps[:,:,8:24:stride,16:48:stride,16:48:stride]
            torch.testing.assert_close(align_wide(pool,target,stride),target,atol=1.e-6,rtol=0.)

    def test_zero_identity_and_frozen_teacher(self):
        model = I1(ToyVes())
        self.assertFalse(model.core.training)
        self.assertFalse(model.student.training)
        expected = model.core(self.x)
        actual,aux = model(self.x,self.wide,True)
        self.assertEqual(len(actual),5)
        for a,b in zip(expected,actual):
            torch.testing.assert_close(a,b,atol=0.,rtol=0.)
        self.assertTrue(torch.equal(aux['teacher'],expected[0][:,1:]-expected[0][:,:1]))
        self.assertFalse(aux['teacher'].requires_grad)
        self.assertEqual(aux['sdf_logits'].shape,self.x.shape)
        self.assertEqual(tuple(aux['center_logits'].shape),(1,1,8,16,16))
        model.eval()
        model.decoder.deep_supervision = False
        self.assertFalse(model.deep_supervision)
        self.assertTrue(model.core.decoder.deep_supervision)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(self.x,self.wide2),expected[0]))
        model.deep_supervision = True
        self.assertTrue(model.decoder.deep_supervision)

    def test_trainable_part_and_outer_influence(self):
        model = I1(ToyVes(),checkpointing=True)
        opt = optimizer_for(model)
        groups = {g['name']:g['peak_lr'] for g in opt.param_groups}
        self.assertEqual(groups,dict(wide_and_aux=2.e-4,v_deep=2.e-6,v_tail=3.e-6))
        self.assertFalse(any(p.requires_grad for p in model.student.bsf.parameters()))
        for i,stage in enumerate(model.student.encoder.stages):
            self.assertTrue(all(p.requires_grad==(i>=3) for p in stage.parameters()))
        for modules in (model.decoder.decoder_blocks,model.decoder.mask_heads,
                        model.decoder.up_projections):
            for i,stage in enumerate(modules):
                self.assertTrue(all(p.requires_grad==(i>=2) for p in stage.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.decoder.bottleneck_mask.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.student.bottleneck.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.student.msag.parameters()))
        self.assertTrue(all(a.data_ptr()!=b.data_ptr()
                            for a,b in zip(model.core.parameters(),model.student.parameters())))
        before = {k:v.clone() for k,v in model.core.state_dict().items()}
        def total_grad(module):
            return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            out,aux = model(self.x,self.wide,True)
            loss = out[0].square().mean() + .025*aux['center_logits'].square().mean() \
                         + .05*aux['sdf_logits'].square().mean()
            loss.backward()
            self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters() if p.requires_grad))
            self.assertGreater(total_grad(model.fuse4.write),0.)
            self.assertGreater(total_grad(model.fuse8.write),0.)
            self.assertGreater(total_grad(model.student.encoder.stages[3]),0.)
            self.assertGreater(total_grad(model.student.encoder.stages[4]),0.)
            # Zero writes protect the initial predictions. Upstream context
            # gradients can first be non-zero after the first successful step.
            if step==0:
                self.assertEqual(total_grad(model.context),0.)
            else:
                self.assertGreater(total_grad(model.context),0.)
                self.assertGreater(total_grad(model.fuse4.gate),0.)
                self.assertGreater(total_grad(model.fuse8.gate),0.)
            opt.step()
        self.assertTrue(all(torch.equal(before[k],v) for k,v in model.core.state_dict().items()))
        self.assertFalse(any(stage._forward_hooks for stage in model.student.encoder.stages))
        with torch.no_grad():
            model.eval()
            model.deep_supervision=False
            result = model(self.x,self.wide)
            self.assertGreater((result-model(self.x,self.wide2)).abs().max().item(),0.)
            state = model.compact()
            self.assertFalse(any(k.startswith('core.') for k in state))
            new = I1(copy.deepcopy(model.core),checkpointing=False).eval()
            new.deep_supervision=False
            new.restore(state)
            self.assertTrue(torch.equal(result,new(self.x,self.wide)))
            with self.assertRaises(ValueError):
                new.restore({})

    def test_schedule(self):
        opt = optimizer_for(I1(ToyVes()))
        for step,ratio in [(0,1/250.),(249,1.),(9999,.1)]:
            set_lr(opt,step)
            for group in opt.param_groups:
                self.assertAlmostEqual(group['lr']/group['peak_lr'],ratio,places=9)
        with self.assertRaises(ValueError):
            set_lr(opt,10000)

    def test_incompatible_inputs(self):
        core = ToyVes()
        core.encoder = nn.Identity()
        with self.assertRaisesRegex(ValueError,'encoder'):
            I1(core)
        model = I1(ToyVes())
        with self.assertRaises(ValueError):
            model(self.x,self.wide[:,:,:8])
        model.student.encoder.stages[2] = nn.Identity()
        with self.assertRaises(ValueError):
            model(self.x,self.wide)
        self.assertFalse(any(stage._forward_hooks for stage in model.student.encoder.stages))


if __name__ == '__main__':
    unittest.main()
