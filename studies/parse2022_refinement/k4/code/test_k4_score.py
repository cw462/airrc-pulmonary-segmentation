"""Synthetic native-grid masks for the K4 scorer."""
import unittest

import numpy as np
from scipy.spatial import cKDTree

from evaluate_airrc import surface_points
from k4_score import _surface, apply, score


class TestScore(unittest.TestCase):
    sp = np.array([2., .7, .9])
    direction = (0., 1., 0., -1., 0., 0., 0., 0., 1.)

    def test_surface_with_image_edges(self):
        mask = np.zeros((12, 15, 17), bool)
        mask[:5, 4:9, 1:14] = True
        mask[3:6, :, -3:] = True
        mask[3, 5, 4] = False
        actual, _ = _surface(mask, self.sp)
        np.testing.assert_array_equal(actual, surface_points(mask, self.sp))

    def test_accepted_blocks_and_physical_metrics(self):
        y = np.zeros((19, 16, 32), bool)
        y[3, 4, 3:27] = y[13, 8, 3:27] = True
        v = y.copy()
        v[3, 4, 17:27] = False
        v[9, 9, 10:14] = True
        original = v.copy()
        blocks = [(3, 4, 17, 27), (9, 9, 10, 14), (13, 8, 3, 13), (11, 10, 12, 14)]
        ids = np.arange(y.size).reshape(y.shape)
        vox = [ids[z, j, a:b] for z, j, a, b in blocks]
        count = np.array(list(map(len, vox)))
        c = dict(idx=np.concatenate(vox), group=np.repeat(np.arange(4), count),
                 add=np.array([True, False, False, True]), size=count)
        policies = dict(correct=[1, 1, 0, 0], mixed=[1, 1, 1, 1], keep=[0] * 4)
        rows = score(y, v, self.sp, self.direction, c, policies, full=True)
        self.assertEqual([r["method"] for r in rows], ["V90k", "correct", "mixed", "keep"])
        base, good, mixed, keep = rows
        np.testing.assert_array_equal(v, original)
        np.testing.assert_array_equal(apply(v, c, policies["correct"]), y)
        self.assertEqual(base["bdr80"], 50.)
        self.assertAlmostEqual(base["fp_ml"], 4 * np.prod(self.sp) / 1000.)
        self.assertAlmostEqual(base["fn_ml"], 10 * np.prod(self.sp) / 1000.)
        for metric in ("dice", "bdr80", "cldice", "nsd", "tsens", "tprec"):
            self.assertAlmostEqual(good[metric], 100.)
        self.assertEqual((good["gained"], good["lost"], good["hd95"]), (1, 0, 0.))
        self.assertEqual((mixed["gained"], mixed["lost"], mixed["bdr80"]), (1, 1, 50.))
        self.assertEqual((mixed["fix_fn"], mixed["new_fp"], mixed["fix_fp"], mixed["new_fn"]),
                         (10, 2, 4, 10))
        self.assertEqual((mixed["n_add"], mixed["n_drop"]), (2, 2))
        self.assertEqual({**base, "method": "keep"}, keep)
        for row in rows:
            take = policies.get(row["method"], [0] * 4)
            pred = apply(v, c, take)
            a, b = surface_points(y, self.sp), surface_points(pred, self.sp)
            forward = np.percentile(cKDTree(a).query(b)[0], 95)
            backward = np.percentile(cKDTree(b).query(a)[0], 95)
            self.assertAlmostEqual(row["hd_pred_gt"], forward)
            self.assertAlmostEqual(row["hd_gt_pred"], backward)
            self.assertAlmostEqual(row["hd95"], max(forward, backward))


if __name__ == "__main__":
    unittest.main()
