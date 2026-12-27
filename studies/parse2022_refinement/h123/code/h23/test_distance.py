"""CPU-only H2 checks. SciPy is the independent oracle for these tests only."""
import unittest

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F

from h23run.distance import _band_target, _squared_edt, distance_loss


class DistanceChecks(unittest.TestCase):
    def test_separable_transform(self):
        rng = np.random.default_rng(2026)
        for shape in [(1, 1, 2), (2, 5, 9), (13, 17, 19)]:
            seed = rng.random((4, 1, *shape)) < .025
            seed[0] = False
            seed[1] = False
            seed[1, 0, 0, 0, 0] = True
            seed[2] = True
            out = _squared_edt(torch.from_numpy(seed)).numpy()
            for i, s in enumerate(seed[:, 0]):
                if s.any():
                    expected = np.minimum(np.rint(distance_transform_edt(~s)**2), 10)
                else:
                    expected = np.full(shape, 10)
                np.testing.assert_array_equal(out[i, 0], expected)

    def test_band_and_diagonals(self):
        y = torch.zeros(1, 1, 8, 8, 10)
        y[0, 0, 0, 0, 0] = 1.
        valid = torch.ones_like(y, dtype=torch.bool)
        target, inside, outside = _band_target(y, valid)
        self.assertTrue(inside[0, 0, 0, 0, 0])
        self.assertAlmostEqual(float(target[0, 0, 0, 0, 0]), 1/3)
        self.assertAlmostEqual(float(target[0, 0, 1, 1, 1]), -np.sqrt(3)/3)
        self.assertTrue(outside[0, 0, 1, 2, 2])    # exactly 3 voxels
        self.assertEqual(float(target[0, 0, 1, 2, 2]), -1.)
        self.assertFalse(outside[0, 0, 1, 0, 3])   # sqrt(10) > 3
        self.assertFalse(outside[0, 0, 0, 0, -1])  # no wrap

    def test_validity_and_zero_grad(self):
        y = torch.zeros(4, 1, 4, 5, 9)
        valid = torch.ones_like(y, dtype=torch.bool)
        valid[0] = False
        y[1] = 1.
        y[2, ..., :3] = 1.
        valid[2, ..., 3:] = False    # padding relabelled zero
        y[3, ..., :2] = 1.
        valid[3, ..., 2:6] = False   # valid opposite-class centres too far away
        p = torch.randn_like(y, requires_grad=True)
        loss, stats = distance_loss(p, y, valid)
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.)
        self.assertEqual(int(torch.count_nonzero(p.grad)), 0)
        self.assertEqual(float(stats["band_voxels"]), 0.)

    def test_manual_balance_and_gradient(self):
        y = torch.zeros(2, 1, 4, 6, 8)
        y[0, 0, 1, 2, 3] = 1.
        y.requires_grad_()
        valid = torch.ones_like(y, dtype=torch.bool)
        valid[0, ..., :2] = False
        p = torch.linspace(-1., 1., y.numel()).reshape_as(y).requires_grad_()
        loss, stats = distance_loss(p, y, valid, (.8, .8, .8))
        target, a, b = _band_target(y, valid)
        errors = F.smooth_l1_loss(p.tanh(), target, beta=.2, reduction='none')
        torch.testing.assert_close(loss, .25*(errors[a].mean()+errors[b].mean()))
        torch.testing.assert_close(loss.detach(), .5*(stats['band_inner']+stats['band_outer']))
        self.assertTrue(all(x.ndim == 0 and not x.requires_grad for x in stats.values()))
        loss.backward()
        self.assertIsNone(y.grad)
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(float(p.grad.abs().sum()), 0.)
        self.assertFalse(torch.any(p.grad[~(a | b)] != 0))

    def test_signed_empty_and_spacing(self):
        p = torch.zeros((1, 1, 3, 3, 3), dtype=torch.float16, requires_grad=True)
        y = torch.zeros_like(p)
        y[..., 1, 1, 1] = 1.
        valid = torch.ones_like(y, dtype=torch.bool)
        with self.assertRaises(ValueError):
            distance_loss(p, y, valid, (.8, 1., .8))
        loss, _ = distance_loss(p, y, valid)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertTrue(torch.all(p.grad[y == 1] < 0))
        self.assertTrue(torch.all(p.grad[y == 0] > 0))


if __name__ == '__main__':
    unittest.main()
