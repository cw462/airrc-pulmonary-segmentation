import unittest

import numpy as np

from k4_features import extract


class TestActions(unittest.TestCase):
    def setUp(self):
        self.v = np.zeros((21, 23, 24), bool)
        self.v[2:19, 9:12, 9:12] = True
        self.ct = np.where(self.v, 345, -610).astype(np.int16)
        self.k2, self.k3 = self.v.copy(), self.v.copy()
        self.sp = np.array([1.6, .8, .8])
        self.full = np.arange(self.v.size)
        self.aux = np.column_stack((self.full / 1000., -self.full / 200.))

    def run_case(self, h=None, j=None):
        row = extract(self.ct, self.v, self.k2, self.k3, self.sp, self.full, self.aux, h, j)
        idx, g = row['idx'], row['group']
        np.testing.assert_array_equal(row['size'], np.bincount(g))
        np.testing.assert_array_equal(row['add'][g], ~self.v.ravel()[idx])
        self.assertEqual(row['x'].shape, (len(row['size']), len(row['names'])))
        self.assertEqual(row['x'].dtype, np.float32)
        self.assertEqual(row['names'].dtype.kind, 'U')
        self.assertLessEqual(len(row['names']), 60)
        self.assertTrue(np.isfinite(row['x']).all())
        return row, dict(zip(row['names'], row['x'].T))

    def test_blocks_and_sparse_feature_alignment(self):
        # Z=7 and Z=8 touch but lie in separate physical boxes.
        self.k2[6, 10, 12] = True
        self.k3[7, 11, 13] = True
        self.k3[8, 11, 13] = True
        self.k2[6, 10, 11] = False
        self.k3[6, 10, 11] = False
        r, f = self.run_case()
        np.testing.assert_array_equal(r['add'], [True, True, False])
        np.testing.assert_array_equal(r['size'], [2, 1, 1])
        np.testing.assert_allclose(f['k2_fraction'], [.5, 0., 1.])
        np.testing.assert_allclose(f['k3_fraction'], [.5, 1., 1.])
        np.testing.assert_allclose(f['agreement'], [0., 0., 1.])
        for gi in range(len(r['size'])):
            loc = r['idx'][r['group'] == gi]
            expected = self.aux[loc].mean(0)
            np.testing.assert_allclose([f['v_margin'][gi], f['k3_proto'][gi]], expected)
        ids = np.sort(r['idx'])
        s = extract(self.ct, self.v, self.k2, self.k3, self.sp, ids, self.aux[ids])
        np.testing.assert_array_equal(r['x'], s['x'])
        with self.assertRaisesRegex(ValueError, 'Missing'):
            extract(self.ct, self.v, self.k2, self.k3, self.sp, ids[1:], self.aux[ids[1:]])

    def test_extended_directions(self):
        h, j = self.v.copy(), self.v.copy()
        h[5, 10, 10] = False
        h[6, 11, 15] = True
        j[6, 8, 10] = True
        j[9, 10, 9] = False
        r, f = self.run_case(h, j)
        self.assertEqual(len(r['idx']), 2)
        np.testing.assert_array_equal(f['h_drop'], [0, 1])
        np.testing.assert_array_equal(f['j_add'], [1, 0])
        np.testing.assert_array_equal(f['on_axis'], [0, 1])
        np.testing.assert_allclose(f['axis_mm'], [1.6, 0])
        np.testing.assert_allclose(f['radius_mm'], [1.6, 1.6])
        self.assertGreater(f['normal_contrast'][0], 0.)
        self.assertAlmostEqual(f['contact_mm2'][0], 1.28, places=5)

    def test_empty_and_single_direction(self):
        r, _ = self.run_case()
        self.assertEqual(r['x'].shape[0], 0)
        self.k2[3, 10, 10] = False
        drop, _ = self.run_case()
        np.testing.assert_array_equal(drop['add'], [False])
        self.k2[:] = self.v
        self.k3[0, 0, 0] = True
        add, f = self.run_case()
        np.testing.assert_array_equal(add['add'], [True])
        np.testing.assert_array_equal(add['names'], r['names'])
        self.assertEqual(f['contact_mm2'][0], 0.)


if __name__ == '__main__':
    unittest.main()
