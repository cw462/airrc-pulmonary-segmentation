"""Synthetic training tests. No project data, labels or GPU are required."""
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lrun import data


class ProjectionTests(unittest.TestCase):
    def test_transpose_crop_half_voxel(self):
        shape = (10, 8, 12)
        transpose = (2,0,1)
        sp = (1.6, .8, .4)
        geo = (shape[::-1], (0.,)*3, tuple(np.eye(3).ravel()), sp[::-1])
        props = dict(spacing=sp, shape_before_cropping=(12,10,8),
                     bbox_used_for_cropping=((2,10),(1,7),(3,7)),
                     shape_after_cropping_and_before_resampling=(8,6,4))
        dst = (4,12,4)
        mapping = data.projection(geo, props, transpose, dst)
        q = np.array([[1,3,2],[6,6,9],[4,2,10]])
        grid = data.native_to_grid(q, props, transpose, dst)
        self.assertEqual(grid.dtype, np.float32)
        np.testing.assert_allclose(grid, [[-.25,.5,0],[3.25,10.5,3],[3.75,6.5,-1]])
        # Downsample X by two (half ties upwards), double Z, crop Y.
        raw = np.arange(np.prod(shape)).reshape(shape)
        expected = raw[1:7,3:7,3:10:2].repeat(2,axis=0).transpose(transpose)
        np.testing.assert_array_equal(data.project_native(raw,mapping), expected)
        with self.assertRaisesRegex(ValueError,'0.8 mm'):
            data.projection(geo, props, transpose, (4,13,4))
        mask = (raw % 5 == 1)
        self.assertEqual(data._alignment(mask, mapping, (expected % 5 == 1)), 1.)
        with self.assertRaisesRegex(ValueError,'GT Dice'):
            data._alignment(mask, mapping, expected % 5 != 1)

    def test_split_mismatch_stops_before_data_access(self):
        keys = [f'k{i}' for i in range(100)]
        split = dict(train=keys[:64], val=keys[64:80], test=keys[80:])
        bad = SimpleNamespace(v=SimpleNamespace(SPLIT=split), train=keys[:64],
                              native=dict.fromkeys(keys[:65]))
        with self.assertRaisesRegex(ValueError,'train64'):
            data.prepare(bad)

    @unittest.skipUnless(importlib.util.find_spec('SimpleITK'), 'SimpleITK not installed')
    def test_native_rows_mmap_resume_and_corruption(self):
        import SimpleITK as sitk
        shape = (10,9,8)
        order = (1,2,0)
        gt = np.zeros(shape, np.uint8)
        gt[2:8,1:7,2:6] = 1
        v = np.roll(gt,1,axis=2)
        ct = np.arange(np.prod(shape),dtype=np.int16).reshape(shape)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = [root / (k+'.nii.gz') for k in ('ct','gt','v')]
            for path, arr in zip(paths,(ct,gt,v)):
                h = sitk.GetImageFromArray(arr)
                h.SetSpacing((.8,)*3)
                sitk.WriteImage(h, str(path))
            # First transposed slab is outside the crop.
            y = gt.transpose(order)[1:]
            props = dict(spacing=(.8,)*3, shape_before_cropping=gt.transpose(order).shape,
                         bbox_used_for_cropping=((1,9),(0,8),(0,10)),
                         shape_after_cropping_and_before_resampling=y.shape)
            ds = SimpleNamespace(load_case=lambda k: (ct.transpose(order)[None,1:], y[None], props))
            proj = SimpleNamespace(v=SimpleNamespace(PLANS=SimpleNamespace(transpose_forward=order)),
                                   native={'k':paths}, dataset=ds, input_id='src', protocol_id='seq',
                                   site=SimpleNamespace(extract_reference_branches=lambda *args:dict(branches=[]),skeleton_coordinates=lambda m:np.argwhere(m)[:1]))
            info, built = data._prepare_case(proj,'k',root)
            self.assertTrue(built)
            self.assertEqual(info['alignment'],1.)
            xyz = info['xyz']
            pts = info['points']
            self.assertIsInstance(pts,np.memmap)
            self.assertTrue((np.diff(xyz[:,0])>=0).all())
            self.assertTrue((xyz>=0).all() and (xyz < y.shape).all())
            ix = tuple(xyz.astype(int).T)
            np.testing.assert_array_equal(pts[:,48],v.transpose(order)[1:][ix])
            np.testing.assert_array_equal(pts[:,50],y[ix])
            self.assertEqual(pts[:,49].sum(),1)
            self.assertEqual(pts[:,51].sum(),1)
            np.testing.assert_allclose(pts[:,5], ct.transpose(order)[1:][ix]/500, atol=.001)
            del xyz, pts
            with patch.object(data,'encode',side_effect=AssertionError('Unexpected rebuild')):
                _, built = data._prepare_case(proj,'k',root)
                self.assertFalse(built)
                with Path(info['xyz'].filename).open('ab') as f:
                    f.write(b'corrupt')
                with self.assertRaisesRegex(ValueError,'Corrupt'):
                    data._prepare_case(proj,'k',root)


class PatchTests(unittest.TestCase):
    def test_empty_and_short_pool_half_open(self):
        xyz=np.array([[.4,1,1],[.5,1,1],[1,4.5,1],[3,4,1.25],[4.5,1,1]],np.float32)
        info=dict(points=np.zeros((5,58),np.float16),xyz=xyz,node=np.arange(5),
                  strata=np.zeros((5,4),np.uint8))
        p,q,valid,ids,w=data._sample_points(info,np.ones(3),4,(0,2),np.random.default_rng(7),50)
        self.assertEqual(set(ids),{1,3})
        self.assertTrue(np.all(w==1))
        self.assertTrue(np.all(q[ids==1]==[3.5,0,3]))
        self.assertTrue(np.all(q[ids==3]==[1,3,2.75]))
        p,q,valid,ids,w=data._sample_points(info,np.full(3,10),4,(),np.random.default_rng(7),50)
        self.assertFalse(valid.any() or p.any() or q.any() or w.any())

    def test_overlapping_weights(self):
        flags=np.zeros((100,4),np.uint8)
        flags[:10,0]=1
        flags[50:70,1]=1
        flags[10:55,2]=1
        flags[:90,3]=1
        ix,w=data.draw(np.arange(100),flags,np.random.default_rng(1),400000)
        self.assertLess(w.max(),3.34)
        self.assertAlmostEqual(float(w.mean()),1.,delta=.006)
        self.assertAlmostEqual(float((w*(ix<10)).mean()),.1,delta=.003)
        self.assertGreater((ix<10).mean(),.2)

    def test_vmatch_rng_and_independent_sampling(self):
        shape = (10,11,12)
        xyz = np.indices(shape).reshape(3,-1).T.astype(np.float32)
        x = np.arange(np.prod(shape),dtype=np.float32).reshape(shape)
        y = np.zeros(shape, np.int8)
        y[1:9,4:7,3:10] = 1
        pts = np.zeros((len(xyz),58),np.float16)
        pts[:,0] = x.ravel()
        info = dict(shape=shape,fg=data.foreground(y==1),points=pts,xyz=xyz,node=np.arange(len(pts)),strata=np.zeros((len(pts),4),np.uint8),**{k:np.ones(1) for k in data.GRAPH_FIELDS})
        keys = ('a','b','c')
        ds = SimpleNamespace(load_case=lambda k:(x[None],y[None],{}))
        project = SimpleNamespace(dataset=ds,train=keys,cache=dict.fromkeys(keys,info))
        for k in (0,19,499,500):
            ex = data.batch(project,k,side=6,count=30)
            alt = data.batch(project,k,side=6,count=2)
            np.testing.assert_array_equal(ex['data'],alt['data'])
            self.assertEqual(ex['data'].shape,(2,1,6,6,6))
            self.assertEqual(ex['points'].shape,(2,30,58))
            self.assertTrue(ex['valid'].all())
            self.assertEqual(ex['valid'].dtype,np.bool_)
            self.assertEqual(ex['points'].dtype,np.float32)
            rng = np.random.default_rng([2026,811,k])
            self.assertEqual(ex['keys'],[keys[rng.integers(len(keys))] for _ in range(2)])
            for j in range(2):
                upper = np.array(shape)-6
                if j:
                    origin = np.clip(info['fg'][rng.integers(len(info['fg']))]-3,0,upper)
                else:
                    origin = rng.integers(np.zeros(3,int),upper+1)
                axes = tuple(np.flatnonzero(rng.random(3)<.5))
                gain = np.float32(rng.uniform(.9,1.1))
                expected = np.flip(x[tuple(map(slice,origin,origin+6))],axes)*gain
                np.testing.assert_array_equal(ex['data'][j,0],expected)
                idx = tuple(ex['xyz'][j].astype(int).T)
                values = ex['points'][j,:,0]
                self.assertGreater(len(np.unique(values)),1)
                np.testing.assert_array_equal(expected[idx],values*gain)


if __name__ == '__main__':
    unittest.main()
