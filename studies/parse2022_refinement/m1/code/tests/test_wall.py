"""Synthetic native-grid profile and target tests without a CT or model dependency."""
import unittest

import numpy as np
from scipy.ndimage import distance_transform_edt

from lrun import wall


def first(mask):
    return np.argwhere(mask)[:1]


def axis(mask):
    """Centres for this rectangular vessel, expressed in the supplied crop."""
    return np.array([(z, *np.median(np.argwhere(s), axis=0).astype(int))
                     for z,s in enumerate(mask) if s.any()])


class WallTests(unittest.TestCase):
    def test_native_candidates_and_axis(self):
        v = np.zeros((31,49,71), bool)
        v[10:21,20:29,30:41] = True
        sp = (2.1, 1., float(np.float32(.8)))
        box, a, sk, coords = wall.geometry(v, sp, axis)
        self.assertTrue(all(s.start > 0 for s in box))
        self.assertEqual(coords.dtype, np.int32)
        observed = np.zeros_like(v)
        observed[box][tuple(coords.T)] = True
        expected = distance_transform_edt(~v, sampling=sp) <= 1.6 + 1.e-6
        np.testing.assert_array_equal(observed, expected)
        self.assertTrue(observed[15, 24, 42])
        self.assertFalse(observed[21, 24, 32])
        self.assertEqual(np.count_nonzero(sk), 11)
        self.assertTrue(observed[box][sk].all())
        self.assertTrue(observed[v].all())
        np.testing.assert_array_equal(a, v[box])

    def test_feature_order_and_chunk_boundaries(self):
        v = np.zeros((9, 11, 12), bool)
        v[2:7,3:8,4:9] = True
        sp = (1.6, 1., .8)
        box, a, sk, coords = wall.geometry(v, sp, axis)
        ct = (np.indices(v.shape)[2] * 350 - 1700).astype(np.int16)
        before = ct.copy()

        def gathered(chunk):
            z = np.empty((len(coords), 49), dtype=np.float16)
            offset = 0
            for sl, rows in wall.features(ct[box], a, coords, sp, chunk=chunk):
                self.assertEqual(sl.start, offset)
                self.assertEqual(sl.stop, offset + len(rows))
                self.assertEqual(rows.dtype, np.float16)
                z[sl] = rows
                offset = sl.stop
            self.assertEqual(offset, len(coords))
            return z

        f = gathered(19)
        np.testing.assert_array_equal(f, gathered(len(coords)))
        idx = tuple(coords.T)
        self.assertTrue(np.isfinite(f).all())
        self.assertEqual(wall.FEATURES, 49)
        np.testing.assert_array_equal(f[:, -1], a[idx])
        np.testing.assert_array_equal(f[:, 27], a[idx])
        np.testing.assert_allclose(f[:, 5], np.clip(ct[box][idx], -1000, 1100)/500, atol=.0011)
        # The outward normal on the right wall points towards rising HU.
        ii = np.flatnonzero((coords==[4, 5, 8]).all(axis=1))[0]
        self.assertGreater(f[ii, 6], f[ii, 4])
        self.assertGreater(f[ii, 26], f[ii, 28])
        np.testing.assert_array_equal(ct, before)

    def test_targets_against_full_native_edt(self):
        sp = (2., 1.2, float(np.float32(.8)))
        rng = np.random.default_rng(17)
        gt = rng.uniform(size=(13,19,23)) < .2
        v = rng.uniform(size=gt.shape) < .09
        box = (slice(2,11), slice(4,15), slice(6,18))
        v[:2] = v[11:] = False
        v[:,:4] = v[:,15:] = False
        v[:,:,:6] = v[:,:,18:] = False
        coords = np.argwhere(np.ones_like(v[box]))
        rng.shuffle(coords)
        f = wall.targets(gt, v, sp, first, box, coords)
        self.assertTrue(f.flags.c_contiguous)
        self.assertEqual(f.dtype, np.float32)
        outside = distance_transform_edt(~gt, sampling=sp)
        inside = distance_transform_edt(gt, sampling=sp)
        anchors = distance_transform_edt(~(v & gt), sampling=sp) <= 1.6 + 1.e-6
        anchors[v] = gt[v]
        sk = wall.skeleton(gt, first)
        for i, ref in enumerate((gt,sk,outside>1.6+1.e-6,anchors,np.clip(outside+inside,0,4))):
            np.testing.assert_allclose(f[:,i],ref[box][tuple(coords.T)],atol=1.e-6)

    def test_anchor_and_no_overlap(self):
        gt = np.zeros((1,1,13), bool)
        v = np.zeros_like(gt)
        gt[0,0,:2] = True
        v[0,0,1:3] = True
        v[0,0,10] = True
        sp = (1.,1.,float(np.float32(.8)))
        box,a,_,coords = wall.geometry(v,sp,first)
        out = wall.targets(gt,v,sp,first,box,coords)
        at = {int(p[2]): t for p,t in zip(coords,out)}
        # Background V is unreliable even near a true anchor. Additions can use it only
        # when an actual V and GT intersection also exists within the same physical radius.
        self.assertEqual(at[2][3],0)
        self.assertEqual(at[3][3],1)
        self.assertEqual(at[3][2],0)
        self.assertEqual(at[4][2],1)
        self.assertEqual(at[10][4],4.)
        self.assertEqual(at[11][3],0)
        gt[...] = False
        gt[0,0,8] = True
        out = wall.targets(gt,v,sp,first,box,coords)
        self.assertFalse(out[:,3].any())

    def test_invalid_grids(self):
        a = np.ones((3,3,3), bool)
        for sp in [(1.,1.), (1.,0.,1.), (1.,np.nan,1.)]:
            with self.assertRaises(ValueError):
                wall.geometry(a,sp,first)
        with self.assertRaises(ValueError):
            wall.geometry(a,(1.,1.,1.),lambda v: np.array([[10,0,0]]))


if __name__ == '__main__':
    unittest.main()
