"""J2 unit tests. Synthetic data only."""
import unittest
import torch
from jrun.tube import Tube, tube_loss, _signed_update, _AXES


class TubeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(321)
        self.net = Tube(8,6)

    def test_signed_and_zero_derivative(self):
        raw = torch.tensor([-1.,-1.,0.,1.,1.,1.],requires_grad=True)
        q = torch.tensor([1.,0.,.5,.9,.9,.1])
        r = torch.tensor([1.,1.,.5,1.,0.,1.])
        result = _signed_update(raw,q,r)
        self.assertGreater(result[0],result[1])
        self.assertGreater(result[3],result[4])
        self.assertGreater(result[3],result[5])
        self.assertEqual(result[2],0.)
        result.sum().backward()
        self.assertTrue((raw.grad>0.).all())

    def test_no_wrap_and_isotropic_gathers(self):
        e = torch.zeros(1,1,7,7,7)
        e[...,0] = 1.
        f = torch.zeros(1,13,7,7,7)
        for bank in (self.net.near,self.net.far):
            torch.testing.assert_close(bank.flatten(1).sum(1),torch.ones(26))
            k = bank.size(4)
            coords = torch.stack(torch.meshgrid(*[torch.arange(k)-k//2]*3,indexing='ij')).float()
            offsets = (bank*coords).sum((2,3,4))
            torch.testing.assert_close(offsets.norm(dim=1),torch.full((26,),float(k//2)))
        b,p,r = self.net.path_support(e,f)
        for arr in (b,p,r):
            self.assertEqual(arr[..., -1].abs().max().item(),0.)

    def test_lateral_competition_and_ablation(self):
        e = torch.zeros(1,1,9,9,9)
        e[:,:,4,4,:] = 1.
        f = torch.zeros(1,13,9,9,9)
        f[:,_AXES.index((0,0,1))] = 80.
        r = self.net.path_support(e,f)[2]
        self.assertGreater(r[0,0,4,4,4].item(),.95)
        r2 = self.net.path_support(torch.ones_like(e),f)[2]
        self.assertLess(r2[0,0,4,4,4].item(),.001)
        alt = Tube(8,6,contrast=False)
        r3 = alt.path_support(torch.ones_like(e),f)[2]
        self.assertGreater(r3[0,0,4,4,4].item(),.99)

    def test_zero_init_gradients_and_validity(self):
        half = torch.randn(2,8,5,7,9,requires_grad=True)
        full = torch.randn(2,6,10,14,18,requires_grad=True)
        x = torch.randn(2,1,10,14,18)
        z = torch.randn_like(x,requires_grad=True)
        y = torch.zeros_like(x,dtype=torch.bool)
        y[:,:,2,2,:] = True
        t = torch.zeros_like(x,requires_grad=True)
        delta,aux = self.net(half,full,x,z)
        self.assertEqual(delta.shape,x.shape)
        self.assertEqual(delta.abs().max().item(),0.)
        ce,stats = tube_loss(aux,y,torch.ones_like(y),y,t)
        self.assertTrue(all(v.numel()==1 and not v.requires_grad for v in stats.values()))
        self.assertGreater(stats['tube_pos_cells'],0.)
        self.assertGreater(stats['tube_neg_cells'],0.)
        loss = ((delta-y.float())**2).mean()+.02*ce
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertIsNone(z.grad)
        for layer in (self.net.evidence,self.net.orientation,self.net.write,self.net.verify):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().max(),0.)
        self.assertGreater(half.grad.abs().max(),0.)

    def test_invalid_and_mixed_only(self):
        y = torch.zeros(1,1,8,8,8,dtype=torch.bool)
        y[:,:,::2,::2,::2] = True
        z = torch.ones(1,1,4,4,4,requires_grad=True)
        for valid,center in ((torch.zeros_like(y),y),(torch.ones_like(y),torch.zeros_like(y))):
            loss,stats = tube_loss(dict(tube_verify=z,tube_support=z),y,valid,center,y.float())
            self.assertEqual(loss.item(),0.)
            loss.backward()
            self.assertEqual(z.grad.abs().sum().item(),0.)
