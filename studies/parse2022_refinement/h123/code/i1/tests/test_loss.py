"""I1 training loss regression tests, CPU only, no dataset or model needed."""
import unittest

import numpy as np
import torch

from i1run.loss import _branch_terms, _keep, _sdf_target, refine_loss


class TestI1Loss(unittest.TestCase):
    def sample(self):
        shape = (1,1,6,6,6)
        logits = torch.zeros((1,2,6,6,6), requires_grad=True)
        label = torch.zeros(shape)
        label[0,0,2,2,1:5] = 1.
        teacher = ((2.*label-1.) * 1.25).requires_grad_()
        aux = dict(teacher=teacher,
                   center_logits=torch.zeros(1,1,3,3,3, requires_grad=True),
                   sdf_logits=torch.zeros(shape, requires_grad=True))
        pts = np.array([[2,2,i] for i in range(1,5)])
        path = np.c_[pts,np.full(len(pts),12)]
        valid = np.ones(shape[2:],dtype=bool)
        return logits, aux, label, [(pts,path,.8,valid,{12:.8})]

    def test_formula_and_detach(self):
        z,aux,y,meta = self.sample()
        base,guard,s = refine_loss([z],aux,[y],meta,999)
        self.assertTrue(all(x.ndim==0 and not x.requires_grad for x in s.values()))
        self.assertAlmostEqual(base.item(),float(s['seg_dice_loss']+.25*s['seg_bce']),6)
        self.assertAlmostEqual(guard.item(),float(.05*s['sdf']+.03*s['branch']+
                                                  .025*s['center']+.03*s['keep']),6)
        self.assertAlmostEqual(float(s['path_margin']),1.5,6)
        self.assertEqual(float(s['critical_segments']),1.)
        self.assertAlmostEqual(float(s['keep']),1.,6)
        _,warm,_ = refine_loss(z,aux,y,meta,0)
        self.assertAlmostEqual(float(warm.detach()*1000),guard.item(),6)
        (base+guard).backward()
        for x in (z,aux['center_logits'],aux['sdf_logits']):
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(),0.)
        self.assertIsNone(aux['teacher'].grad)

    def test_critical_inclusive_lower_exclusive_upper(self):
        z,aux,y,meta = self.sample()
        margins = []
        floors = []
        for c in (.799,.8,.8999,.9):
            meta[0][4][12] = c
            _,_,s = refine_loss(z,aux,y,meta,1000)
            margins.append(float(s['path_margin']))
            floors.append(float(s['path_floor']))
        np.testing.assert_allclose(margins,[.5,1.5,1.5,.5],rtol=1.e-6)
        np.testing.assert_allclose(floors, np.array([1,3,3,1])*floors[0],rtol=1.e-6)

    def test_branch_physical_lengths_no_cross_segment(self):
        # Arc lengths .8, 1.6. Only the last point is below margin.
        z = torch.ones(3,3,6)
        z[0,0,3] = -.5
        path = np.array([[0,0,0,1],[0,0,1,1],[0,0,3,1],[2,2,5,2]])
        args = (z, z.detach(), torch.ones_like(z,dtype=torch.bool),path,
                np.array([.8]*3),{1:1.,2:.8})
        floor,margin,count,critical = _branch_terms(*args)
        self.assertAlmostEqual(float(margin),1./3.,6)
        self.assertAlmostEqual(float(floor),0.)
        self.assertEqual((count.item(),critical.item()),(1.,0.))
        # Removing the middle point does not invent an edge over it.
        args[2][0,0,1] = False
        self.assertEqual(float(_branch_terms(*args)[1]),0.)

    def test_saturated_student_receives_branch_gradient(self):
        path = np.array([[0,0,0,3],[0,0,1,3]])
        z = torch.full((2,2,2),-100.,requires_grad=True)
        floor,margin,*_ = _branch_terms(z,torch.ones_like(z),torch.ones_like(z,dtype=torch.bool),
                                        path,.8,{3:.87})
        (.5*(floor+margin)).backward()
        self.assertAlmostEqual(z.grad[0,0,0].item(),-.75,6)
        self.assertAlmostEqual(z.grad[0,0,1].item(),-.75,6)
        self.assertEqual(int(z.grad.count_nonzero()),2)

    def test_keep_does_not_distill_teacher_errors(self):
        t = torch.tensor([1.,-1.,0.,-1.,1.,-2.01]).reshape(1,1,1,1,6)
        fg = torch.tensor([1,1,1,0,0,0],dtype=torch.bool).reshape_as(t)
        z = torch.zeros_like(t,requires_grad=True)
        pos,neg = _keep(z,t,fg,~fg)
        (pos+neg).backward()
        self.assertEqual(z.grad.flatten().tolist(),[-1.,0.,0.,1.,0.,0.])

    def test_padding_and_ignored_voxels(self):
        z,aux,y,meta = self.sample()
        valid = meta[0][3]
        valid[:2] = False
        valid[2,2,1] = False
        y[0,0,5,5,5] = -1.
        base,guard,_ = refine_loss(z,aux,y,meta,999)
        (base+guard).backward()
        ignored = torch.from_numpy(~valid)[None,None] | (y<0)
        self.assertEqual(int(z.grad[ignored.expand_as(z)].count_nonzero()),0)
        self.assertEqual(int(aux['sdf_logits'].grad[ignored].count_nonzero()),0)
        self.assertEqual(int(aux['center_logits'].grad[:,:,0].count_nonzero()),0)

    def test_sdf_exact_and_cropped(self):
        y = torch.zeros((1,1,6,6,6))
        y[0,0,0,0,0] = 1
        valid = torch.ones_like(y,dtype=torch.bool)
        target,inner,outer = _sdf_target(y,valid)
        self.assertAlmostEqual(float(target[0,0,0,0,0]),1./3.,6)
        self.assertAlmostEqual(float(target[0,0,1,1,1]),-np.sqrt(3.)/3.,6)
        self.assertTrue(outer[0,0,3,0,0])
        self.assertFalse(outer[0,0,3,1,0])
        self.assertFalse(outer[0,0,5,0,0])
        self.assertEqual(int(inner.sum()),1)
        valid[0,0,0,0,0] = False
        _,inner,outer = _sdf_target(y,valid)
        self.assertFalse((inner | outer).any())

    def test_empty_or_all_invalid(self):
        z,aux,y,_ = self.sample()
        meta = [([],[],.8,np.zeros(y.shape[2:],dtype=bool),{})]
        base,guard,s = refine_loss(z,aux,y,meta,999)
        self.assertTrue(torch.isfinite(base+guard))
        self.assertEqual(float((base+guard).detach()),0.)
        (base+guard).backward()
        self.assertEqual(int(z.grad.count_nonzero()),0)
        self.assertEqual(float(s['valid_segments']),0.)
        self.assertEqual(float(s['band_voxels']),0.)

    def test_invalid_cache_or_spacing_rejected(self):
        z,aux,y,meta = self.sample()
        for values in ({}, {12:80.}, {12:np.nan}):
            with self.assertRaises(ValueError):
                refine_loss(z,aux,y,[(*meta[0][:4],values)],1)
        pts,path,_,valid,hard = meta[0]
        with self.assertRaises(ValueError):
            refine_loss(z,aux,y,[(pts,path,[.8,.8,1.6],valid,hard)],1)


if __name__ == '__main__':
    unittest.main()
