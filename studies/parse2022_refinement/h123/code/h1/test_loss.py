"""CPU checks for the H1 training objective. Run with python test_loss.py."""
import math
import unittest
import numpy as np
import torch

from h1run.loss import refine_loss


def inputs(batch=1):
    shape = (4, 4, 4)
    outputs = torch.zeros((batch, 2, *shape))
    teacher = torch.full((batch, 1, *shape), -1.)
    aux_logits = torch.zeros((batch, 1, 2, 2, 2))
    labels = torch.zeros_like(teacher, dtype=torch.long)
    ordered = []
    for i in range(batch):
        center = np.array([[0, 0, k] for k in range(3)], dtype=np.int32)
        path = np.column_stack((center, np.full(3, 17, np.int32)))
        labels[i, 0, 0, 0, :3] = 1
        teacher[i, 0, 0, 0, :3] = 10.
        ordered.append((center, path, (.8, .8, .8), np.ones(shape, bool)))
    aux = dict(teacher=teacher.requires_grad_(), center_logits=aux_logits.requires_grad_())
    return outputs.requires_grad_(), aux, labels, ordered


class TestH1Loss(unittest.TestCase):
    def test_exact_terms_and_gradients(self):
        out, aux, labels, meta = inputs()
        base, guard, s = refine_loss([out, None], aux, [labels, None], meta, 999)
        # 3 positives among 64. After pooling, 2 center-positive cells among 8.
        self.assertAlmostEqual(float(base.detach()), 1.-4./36.+.25*math.log(2.), 6)
        target_aux = .5 * (math.log(2.) + (1.-3./7.))
        self.assertAlmostEqual(float(s['aux_center']), target_aux, 6)
        self.assertAlmostEqual(float(s['path_floor']), .35, 6)
        self.assertAlmostEqual(float(s['center_floor']), .25, 6)
        self.assertAlmostEqual(float(s['bg_guard']), .25, 6)
        expected = .05*target_aux + .03*.35 + .025*.25 + .025*.25
        self.assertAlmostEqual(float(guard.detach()), expected, 6)
        for stat in s.values():
            self.assertEqual(stat.ndim, 0)
            self.assertFalse(stat.requires_grad)
        (base + guard).backward()
        self.assertIsNone(aux['teacher'].grad)
        self.assertTrue(torch.isfinite(out.grad).all())
        self.assertLess(out.grad[0, 1, 0, 0, 0].item(), 0)
        self.assertGreater(out.grad[0, 1, 3, 3, 3].item(), 0)
        self.assertLess(aux['center_logits'].grad[0, 0, 0, 0, 0].item(), 0)
        self.assertGreater(aux['center_logits'].grad[0, 0, 1, 1, 1].item(), 0)

    def test_warmup_and_inactive_hinges(self):
        out, aux, y, meta = inputs()
        terms = [refine_loss(out, aux, y, meta, i) for i in (0, 499, 999, 10000)]
        for (base, guard, _), fraction in zip(terms, (.001, .5, 1., 1.)):
            torch.testing.assert_close(base, terms[-1][0])
            torch.testing.assert_close(guard, terms[-1][1] * fraction)
        # At teacher identity the three protection hinges must vanish.
        identical = torch.cat([torch.zeros_like(aux['teacher']), aux['teacher'].detach()], 1)
        _, _, s = refine_loss(identical, aux, y, meta, 50)
        for key in ('center_floor', 'bg_guard', 'path_floor'):
            self.assertAlmostEqual(s[key].item(), 0., 6)

    def test_no_centers_or_valid_samples(self):
        for valid in (True, False):
            out, aux, y, meta = inputs()
            meta = [([], [], .8, np.full((4, 4, 4), valid))]
            base, guard, s = refine_loss(out, aux, y, meta, 10)
            for key in ('aux_valid_patches', 'aux_center', 'center_floor', 'path_floor'):
                self.assertEqual(s[key].item(), 0.)
            (base + guard).backward()
            self.assertTrue(torch.isfinite(out.grad).all())
            self.assertEqual(aux['center_logits'].grad.abs().sum().item(), 0.)
            self.assertIsNone(aux['teacher'].grad)
            if not valid:
                self.assertEqual(base.item() + guard.item(), 0.)
                self.assertEqual(out.grad.abs().sum().item(), 0.)

    def test_partial_cell_and_mixed_batch(self):
        out, aux, y, meta = inputs(2)
        # Both first-patch positive cells touch padding. They must not contribute.
        meta[0][3][1, 1, 1] = False
        meta[0][3][1, 1, 3] = False
        base, guard, s = refine_loss(out, aux, y, meta, 999)
        self.assertEqual(s['aux_valid_patches'].item(), 1)
        self.assertAlmostEqual(s['aux_center'].item(), .5*(math.log(2.)+1.-3./7.), 6)
        (base + guard).backward()
        self.assertEqual(out.grad[0, :, 1, 1, 1].abs().sum().item(), 0.)
        self.assertEqual(aux['center_logits'].grad[0].abs().sum().item(), 0.)
        self.assertGreater(aux['center_logits'].grad[1].abs().sum().item(), 0.)

    def test_physical_weighting_and_segment_boundaries(self):
        out, aux, y, _ = inputs()
        y.zero_()
        path = np.array([[0, 0, 0, 7], [1, 0, 0, 7], [1, 0, 1, 7],
                         [2, 2, 2, 9], [2, 2, 3, 9]], np.int64)
        meta = [(path[:, :3], path, [3., 1., 1.], np.ones((4, 4, 4), bool))]
        idx = tuple(path[:, :3].T)
        with torch.no_grad():
            y[0, 0][idx] = 1
            out[0, 1][idx] = torch.logit(torch.tensor([.1, .5, .9, .75, .75]))
            aux['teacher'][0, 0][idx] = torch.logit(torch.tensor([.8, .8, .8, .95, .95]))
        _, _, s = refine_loss(out, aux, y, meta, 999)
        # First segment's trapezoid weights are 3/8, 4/8, 1/8. Second is capped.
        self.assertAlmostEqual(s['path_floor'].item(), ((.8-.4)+(.85-.75))/2, 6)
        meta[0][3][1, 0, 0] = False
        _, _, s = refine_loss(out, aux, y, meta, 999)
        self.assertAlmostEqual(s['path_floor'].item(), .10, 6)

    def test_reject_misaligned_inputs(self):
        out, aux, y, meta = inputs()
        with self.assertRaises(ValueError):
            refine_loss(out, aux, y, meta, -1)
        with self.assertRaises(ValueError):
            refine_loss(out, dict(aux, center_logits=out[:, :1]), y, meta, 0)
        with self.assertRaises(ValueError):
            refine_loss(out, aux, y, [], 0)
        meta[0][0][0, 0] = 4
        with self.assertRaises(ValueError):
            refine_loss(out, aux, y, meta, 0)


if __name__ == '__main__':
    unittest.main()
