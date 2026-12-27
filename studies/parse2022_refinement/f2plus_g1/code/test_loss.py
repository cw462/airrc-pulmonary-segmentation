"""Run with python test_loss.py. CPU tensors only, no patient data."""
import unittest
import math
import numpy as np
import torch
from parse_run.loss import boundary_band, path_floor, refine_loss


def metadata(shape):
    return (np.empty((0, 3), dtype=np.int64), np.empty((0, 4), dtype=np.int64),
            np.array([.8, .8, .8]), np.ones(shape, bool))


class LossTests(unittest.TestCase):
    def test_inner_outer_sphere_and_invalid(self):
        label = torch.zeros(1, 1, 9, 8, 7, dtype=torch.long)
        label[..., 3, 3, 3] = 1
        ok = torch.ones_like(label, dtype=torch.bool)
        z, y, x = torch.meshgrid(*(torch.arange(n) for n in label.shape[2:]), indexing="ij")
        expected = ((z-3)**2 + (y-3)**2 + (x-3)**2 <= 4)
        self.assertEqual(int(expected.sum()), 33)
        for side in (label, 1-label):
            self.assertTrue(torch.equal(boundary_band(side, ok)[0, 0], expected))
        ok[..., 3, 3, 3] = False
        self.assertFalse(boundary_band(label, ok).any())
        self.assertFalse(boundary_band(1-label, ok).any())
        # Repeated at the corner, without counting anything outside the crop.
        label.zero_()
        label[..., 0, 0, 0] = 1
        expected = (z**2 + y**2 + x**2 <= 4)
        self.assertTrue(torch.equal(boundary_band(label, ok)[0, 0], expected))
        with self.assertRaises(ValueError):
            boundary_band(label, ok, (1., .8, .8))

    def test_threshold_weights_and_gradients(self):
        arr = np.array([[0, j, k, 2*j+1] for j in range(4) for k in range(6)])
        shape = (1, 4, 6)
        valid = np.ones(shape, bool)
        # Hard arc coverages are .8, .9, 1, .6. A tie belongs to background.
        t = torch.full(shape, 2.)
        t[0, 0, 1] = 0.
        t[0, 1, 0] = 0.
        t[0, 3, 1:3] = 0.
        t.requires_grad_()
        z = torch.full(shape, -1., requires_grad=True)
        ordinary = path_floor(z, t, arr, (.8,)*3, valid)
        critical = path_floor(z, t, arr, (.8,)*3, valid, True)
        weights = torch.tensor([.1, .2, .2, .2, .2, .1])
        reference = (t.detach().sigmoid()*weights).sum(-1).clamp_max(.85)
        deficit = reference - z.detach()[0, 0, 0].sigmoid()
        torch.testing.assert_close(ordinary, deficit.mean())
        torch.testing.assert_close(critical, (deficit*torch.tensor([2.,2.,1.,1.])).mean())
        a, = torch.autograd.grad(ordinary, z)
        critical.backward()
        self.assertIsNone(t.grad)
        self.assertTrue((a < 0).all())
        torch.testing.assert_close(z.grad, a*torch.tensor([2.,2.,1.,1.]).view(1,4,1))
        valid[:] = False
        self.assertIsNone(path_floor(z, t, arr, (.8,)*3, valid, True))

    def test_physical_length_and_splits(self):
        # Only one valid 2-edge path. Last point belongs to another segment.
        path = np.array([[0,0,0,2],[0,0,1,2],[1,0,1,2],[1,0,0,7]])
        valid = np.ones((2,1,2), bool)
        z = torch.tensor([[[-2.,1.]],[[4.,-1.]]], requires_grad=True)
        t = torch.full_like(z, 5.)
        expected = .85 - (z.sigmoid()*torch.tensor([[[1.,3.]],[[0.,2.]]])/6).sum()
        val = path_floor(z, t, path, (2.,1.,1.), valid, True)
        torch.testing.assert_close(val, expected)
        val.backward()
        self.assertEqual(float(z.grad[1,0,0]), 0.)
        valid[0,0,1] = False
        self.assertIsNone(path_floor(z, t, path, (2.,1.,1.), valid, True))

    def test_full_objective(self):
        shape = (7, 7, 7)
        item = metadata(shape)
        item[3][0] = False
        y = torch.zeros((1,1,*shape), dtype=torch.long)
        y[..., 3,3,3] = 1
        y[:,:,0] = -1
        z = torch.zeros_like(y, dtype=torch.float32, requires_grad=True)
        teacher = torch.full_like(z, -1., requires_grad=True)
        outputs = [torch.cat((torch.zeros_like(z), z), 1)]
        def calc(arm, step=999):
            return refine_loss(outputs, dict(teacher=teacher), [y], [item], step, arm)
        g_base, g_aux = calc("G1")
        f_base, f_aux = calc("F2plus")
        n = int(item[3].sum())
        expected = 1.-2./(.5*n+2.)+.25*math.log(2.)
        self.assertAlmostEqual(float(g_base.detach()), expected, places=6)
        torch.testing.assert_close(g_base, f_base)
        self.assertAlmostEqual(float(g_aux.detach()), .025*.25, places=6)
        self.assertAlmostEqual(float(f_aux.detach()-g_aux.detach()), .05*math.log(2.), places=6)
        self.assertAlmostEqual(float(calc("F2plus",0)[1].detach()),
                               .025*.25/1000.+.05*math.log(2.), places=6)
        (f_aux-g_aux).backward()
        self.assertIsNone(teacher.grad)
        self.assertLess(float(z.grad[...,3,3,3]), 0.)
        self.assertGreater(float(z.grad[...,3,3,5]), 0.)
        self.assertEqual(float(z.grad[...,3,4,5]), 0.)
        self.assertFalse(z.grad[:,:,0].any())
        item[3][:] = False
        for arm in ("F2plus","G1"):
            self.assertEqual(float(sum(calc(arm)).detach()), 0.)

    def test_center_and_empty(self):
        shape=(3,3,3)
        item = metadata(shape)
        meta=(np.array([[0,0,0]]), *item[1:])
        y = torch.ones(1,1,*shape, dtype=torch.long)
        t = torch.full_like(y, 1., dtype=torch.float32)
        z = torch.zeros_like(t, requires_grad=True)
        out = torch.cat([z*0,z],dim=1)
        for arm in ("G1","F2plus"):
            _, aux = refine_loss(out, dict(teacher=t), y, [meta],999,arm)
            self.assertAlmostEqual(float(aux.detach()), .025*.25,places=6)
            with self.assertRaises(ValueError):
                refine_loss(out,dict(teacher=t),y,
                            [(np.array([[-1,0,0]]),*item[1:])],999,arm)
        for value in (0,1):
            self.assertFalse(boundary_band(y*value, torch.ones_like(y).bool()).any())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
