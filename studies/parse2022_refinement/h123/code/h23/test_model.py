"""Tensor-only tests for H2 phase locations, H3 tangent supervision and both V90k adapters."""
import unittest
import numpy as np
import torch
from h23run.axes import DIRECTIONS,LOOKUP,line_kernels,along_lines,tangent_targets,tangent_loss
from h23run.model import pack8,unpack8,Candidate,optimizer_for,set_lr
from h23run.toy_ves import ToyVes
from h23run.loss import refine_loss


class Mechanisms(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2026)

    def test_phase_order(self):
        a=torch.arange(2*5*12*10*8.).reshape(2,5,12,10,8).requires_grad_()
        phase=pack8(a)
        for z in (0,1):
            for y in (0,1):
                for x in (0,1):
                    offset=z*4+y*2+x
                    torch.testing.assert_close(phase[:,offset::8],a[:,:,z::2,y::2,x::2])
        torch.testing.assert_close(unpack8(phase),a)
        unpack8(phase).sum().backward()
        self.assertTrue((a.grad==1).all())
        with self.assertRaises(ValueError):pack8(a[...,:7])

    def test_all_directions(self):
        for n,axis in enumerate(DIRECTIONS):
            self.assertEqual(LOOKUP[tuple(1+np.array(axis))],n)
            self.assertEqual(LOOKUP[tuple(1-np.array(axis))],n)
        self.assertEqual(len(set(DIRECTIONS)),13)
        a=torch.randn(2,2,5,7,9)
        kernels=line_kernels(2)
        for r in (1,2):
            for n,d in enumerate(DIRECTIONS):
                p=torch.zeros((2,13,*a.shape[2:]))
                p[:,n]=1.
                mapped=along_lines(a,p,kernels,r)
                for center in ((2,3,4),(0,0,0),(4,6,8)):
                    def gather(sign):
                        ix=tuple(np.clip(np.asarray(center)+sign*r*np.asarray(d),0,np.array(a.shape[2:])-1))
                        return a[(slice(None),slice(None))+ix]
                    one,two=gather(-1),gather(1)
                    loc=(slice(None),slice(None))+center
                    expected=torch.cat([(one+two)*.5-a[loc],(one-two).abs()],1)
                    torch.testing.assert_close(mapped[loc],expected)

    def test_sparse_orientation(self):
        path=np.array([[0,0,0,0],[0,0,1,0],[0,1,1,0],
                       [1,1,1,1],[2,2,2,1],[2,2,6,1]],int)
        valid=np.ones((8,8,8),bool)
        e=tangent_targets(path,valid,.8)
        r=tangent_targets(path[::-1],valid,.8)
        np.testing.assert_array_equal(e[0],r[0])
        np.testing.assert_allclose(e[1],r[1])
        self.assertEqual(len(e[0]),2)
        self.assertEqual(np.count_nonzero(e[1][0]),3)
        self.assertEqual(np.count_nonzero(e[1][1]),1)
        raw=torch.zeros(1,13,4,4,4,requires_grad=True)
        ce,stats=tangent_loss(raw,[e])
        self.assertAlmostEqual(ce.item(),1.,places=6)
        self.assertEqual(stats['orient_cells'].item(),2.)
        ce.backward()
        self.assertEqual(int((raw.grad.abs().sum(1)>0).sum()),2)
        valid[:]=False
        self.assertIsNone(tangent_targets(path,valid,.8))
        self.assertEqual(tangent_loss(raw,[None])[0].item(),0.)

    def test_networks(self):
        for arm in ('H2','H3'):
            with self.subTest(arm=arm):
                core=ToyVes().eval()
                x=torch.randn(2,1,24,24,32)
                y=(x>.1).long()
                y[:,:,12,12,2:26]=1
                original=core(x)
                net=Candidate(core,arm)
                opt=optimizer_for(net)
                pts=np.array([[12,12,k] for k in range(2,26)])
                path=np.c_[pts,np.zeros(len(pts),int)]
                items=[(pts,path,[.8]*3,np.ones(x.shape[2:],bool)) for _ in range(2)]
                for k in range(2):
                    set_lr(opt,249+k)
                    opt.zero_grad(set_to_none=True)
                    out,aux=net(x,True)
                    if k==0:
                        self.assertEqual(len(out),5)
                        for a,b in zip(out,original):torch.testing.assert_close(a,b,rtol=0,atol=0)
                    else:
                        self.assertFalse(torch.equal(out[0],original[0]))
                    self.assertFalse(aux['teacher'].requires_grad)
                    torch.testing.assert_close(aux['teacher'],original[0][:,1:2]-original[0][:,:1])
                    base,guard,stats=refine_loss(out,aux,y,items,999+k,arm)
                    self.assertTrue(all(t.numel()==1 and not t.requires_grad for t in stats.values()))
                    (base+guard).backward()
                    self.assertTrue(all(p.grad is None for p in core.parameters()))
                    b=net.branch
                    branch=[b.distance,b.inject] if arm=='H2' else [b.inject_half,b.inject_full,b.dir,b.center]
                    for mod in [net.heads[-1],*branch]:
                        self.assertGreater(float(mod.weight.grad.abs().max()),0.)
                    opt.step()
                net.eval()
                net.decoder.deep_supervision=False
                with torch.no_grad():
                    torch.testing.assert_close(net(x),net(x,True)[0])
                    torch.testing.assert_close(core(x),original[0],rtol=0,atol=0)
                    # The new route can learn changes independently of the copied tail.
                    for name in ('up','blocks','heads'):
                        layer=getattr(net,name)
                        attr={'up':'up_projections','blocks':'decoder_blocks','heads':'mask_heads'}[name]
                        layer.load_state_dict(getattr(core.decoder,attr)[net.first:].state_dict())
                    self.assertFalse(torch.equal(net(x),original[0]))

    def test_validity_and_teacher_detach(self):
        for arm in ('H2','H3'):
            raw=torch.randn(2,2,12,12,12,requires_grad=True)
            t=torch.randn(2,1,12,12,12,requires_grad=True)
            aux=dict(teacher=t,sdf_logits=torch.randn_like(t,requires_grad=True),
                     orient_logits=torch.randn(2,13,6,6,6,requires_grad=True),
                     center_logits=torch.randn(2,1,6,6,6,requires_grad=True))
            items=[([],[],.8,np.zeros((12,12,12),bool))]*2
            base,extra,_=refine_loss(raw,aux,torch.zeros_like(t),items,777,arm)
            self.assertEqual(float((base+extra).detach()),0.)
            (base+extra).backward()
            self.assertIsNone(t.grad)
            self.assertEqual(float(raw.grad.abs().max()),0.)

if __name__=='__main__':unittest.main()
