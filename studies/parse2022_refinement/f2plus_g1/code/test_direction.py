"""Synthetic tests of the optional G1D direction module. No scan files needed."""
import unittest
import torch
from parse_run.direction import DirectionHead, _targets, apply_direction, direction_loss


class DirectionTests(unittest.TestCase):
    def test_zero_and_step(self):
        torch.manual_seed(2026)
        image = torch.randn(2, 1, 32, 34, 30)
        v = torch.randn_like(image, requires_grad=True)
        student = torch.randn_like(image, requires_grad=True)
        label = torch.zeros_like(image, dtype=torch.long)
        label[..., 3:16, 3:16, 3:16] = 1
        valid = torch.ones_like(label, dtype=torch.bool)
        feat = torch.randn(2, 32, 8, 9, 8)
        head = DirectionHead(32)
        opt = torch.optim.AdamW(head.parameters(), lr=3.e-4)
        for i in range(2):
            opt.zero_grad(set_to_none=True)
            scores = head(feat, v, image)
            pred = apply_direction(student, v, scores)
            self.assertEqual(scores.shape, (2, 3, 2, 3, 2))
            if i == 0:
                self.assertTrue(torch.equal(pred, student))
                self.assertFalse(scores.any())
            loss = direction_loss(scores, v, label, valid) + pred.square().mean()
            loss.backward()
            self.assertIsNone(v.grad)
            self.assertGreater(head.fuse[-1].weight.grad.norm().item(), 0.)
            if i:
                self.assertGreater(head.project[0].weight.grad.norm().item(), 0.)
            for p in head.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            opt.step()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertTrue(torch.isfinite(head(feat, v, image)).all())

    def test_signed_multipliers(self):
        z = torch.tensor([-2., 0., 2.]).view(1,1,1,1,3)
        teacher = torch.zeros_like(z)
        for channel, gain in [(0, (.4, .4)), (1, (.2, 1.8)), (2, (1.8, .2))]:
            logits = torch.zeros(1,3,1,1,1)
            logits[:, channel] = 100.
            pred = apply_direction(z, teacher, logits)
            expected = torch.tensor([-2.*gain[0], 0., 2.*gain[1]])
            torch.testing.assert_close(pred.flatten(), expected)
        # A zero predicted residual remains zero; gradient must still reach student.
        student = torch.zeros_like(z, requires_grad=True)
        scores = torch.zeros(1,3,1,1,1,requires_grad=True)
        out = apply_direction(student, teacher, scores)
        self.assertFalse(out.any())
        out.sum().backward()
        self.assertTrue(torch.equal(student.grad, torch.ones_like(student)))
        self.assertFalse(scores.grad.any())

    def test_target_order(self):
        label = torch.tensor([1,1,1,0,1,0,0,1]).view(1,1,1,1,-1)
        # Cells: correct, FN+FP, FN+TN, FP+TP. A tie is V background.
        v = torch.tensor([1.,1.,0.,1.,-1.,-1.,1.,1.]).view_as(label)
        ok = torch.ones_like(v,dtype=torch.bool)
        target, edit, clean = _targets(v, label, ok, (1,1,4))
        expected = torch.tensor([[1., .2, 1./3., .7/1.7],
                                 [0., .4, 2./3., 0.],
                                 [0., .4, 0., 1./1.7]])
        torch.testing.assert_close(target[0,:,0,0], expected)
        self.assertEqual(clean.flatten().tolist(), [True,False,False,False])
        self.assertTrue(torch.equal(~edit,clean))
        scores = torch.zeros(1,3,1,1,4,requires_grad=True)
        loss = direction_loss(scores, v, label, ok)
        torch.testing.assert_close(loss, torch.tensor(3.).log())
        loss.backward()
        g = scores.grad[0,:,0,0]
        self.assertTrue((g[1:,1] < 0).all())
        self.assertTrue(g[0,0] < 0 and g[1,2] < 0 and g[2,3] < 0)

    def test_nonoverlap_and_empty(self):
        # An odd length requires one padded sample on the right. Point 2
        # contributes only to the first cell, and padding creates no labels.
        lab = torch.zeros(1,1,1,1,5,dtype=torch.long)
        lab[...,2] = 1
        t = torch.zeros_like(lab,dtype=torch.float32)
        ok = torch.ones_like(lab,dtype=torch.bool)
        _, edit, _ = _targets(t, lab, ok, (1,1,2))
        self.assertEqual(edit.flatten().tolist(), [True,False])
        lab.zero_()
        s = torch.zeros(1,3,1,1,2,requires_grad=True)
        clean = direction_loss(s,t,lab,ok)
        torch.testing.assert_close(clean, torch.tensor(3.).log()*.25)
        ok.zero_()
        loss = direction_loss(s,t,lab,ok)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertFalse(s.grad.any())

    def test_non_uniform_ranges(self):
        torch.manual_seed(31)
        scores = torch.randn(2,3,4,3,2)*4.
        student = torch.randn(2,1,9,8,7)
        teacher = torch.randn_like(student)
        out = apply_direction(student,teacher,scores)
        delta0 = student - teacher
        delta1 = out - teacher
        self.assertTrue((delta0*delta1 >= 0).all())
        self.assertTrue((delta1.abs() <= 1.8*delta0.abs()+1.e-6).all())
        self.assertTrue((delta1.abs() >= .08*delta0.abs()-1.e-6).all())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
