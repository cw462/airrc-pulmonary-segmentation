"""Synthetic native-grid comparisons to full-mask recomputation."""
import unittest

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from evaluation.branch_metrics import branch_coverages, extract_reference_branches
from evaluation.skeleton_metrics import skeleton_coordinates
from k4_risk import targets


def candidates(v, blocks):
    ids = [np.ravel_multi_index(np.array(block).T, v.shape) for block in blocks]
    sizes = np.array([len(b) for b in blocks])
    return dict(idx=np.concatenate(ids), group=np.repeat(np.arange(len(ids)), sizes),
                add=np.array([not v.flat[b[0]] for b in ids]), size=sizes)


class RiskTests(unittest.TestCase):
    direction = (0., 1., 0., -1., 0., 0., 0., 0., 1.)

    def test_surface_changes(self):
        v = np.zeros((13, 13, 14), bool)
        v[2:11, 2:11, 2:11] = True
        y = np.roll(v, 1, axis=2)
        sp = np.array([2., 1., .7])
        blocks = [[(z, a, x) for z in range(5, 8) for a in range(5, 8)]
                  for x in (2, 10, 11, 1)]
        blocks.append([(0, 0, 0), (0, 0, 1)])
        c = candidates(v, blocks)
        result = targets(y, v, sp, self.direction, c)

        def surf(a):
            return a & ~binary_erosion(a)

        origin = np.argwhere(v | y).min(0)

        def points(a):
            return (np.argwhere(a) - origin) * sp

        ref, pred = points(surf(y)), points(surf(v))
        forward = cKDTree(ref).query(pred)[0]
        reverse = cKDTree(pred).query(ref)[0]
        limit = max(np.percentile(forward, 95), np.percentile(reverse, 95))
        expected = []
        for block, add in zip(blocks, c['add']):
            u = v.copy()
            u[tuple(np.array(block).T)] = add
            if add:
                fresh = points(surf(u) & ~surf(v))
                harm = cKDTree(ref).query(fresh)[0] > limit
            else:
                after = cKDTree(points(surf(u))).query(ref)[0]
                harm = (reverse <= limit) & (after > limit)
            expected.append(min(1., harm.sum() / len(block)))
        np.testing.assert_allclose(result['surface'], expected)
        self.assertEqual(expected[0], 0.)  # Newly exposed face covers the reference.
        self.assertGreater(expected[1], 0.)
        self.assertEqual(expected[-1], 1.)
        np.testing.assert_array_equal(result['q'], [0., 1., 1., 0., 0.])

    def test_physical_length_and_bdr_threshold(self):
        y = np.zeros((8, 8, 15), bool)
        y[4, 4, 2:13] = True
        sp = np.array([1., 1., .5])
        v = y.copy()
        blocks = [[(4, 4, x) for x in (4, 5)],
                  [(4, 4, x) for x in (8, 9, 10)], [(4, 4, 2)], [(3, 4, 7)]]
        c = candidates(v, blocks)
        result = targets(y, v, sp, self.direction, c)
        np.testing.assert_array_equal(result['branch'], [.5, 1., .5, 0.])
        np.testing.assert_allclose(result['lost_mm'], [1., 1.5, .25, 0.])
        graph = extract_reference_branches(skeleton_coordinates(y), sp[::-1], self.direction)
        for i, block in enumerate(blocks):
            u = v.copy()
            u[tuple(np.array(block).T)] = c['add'][i]
            after, _ = branch_coverages(graph, u)
            self.assertEqual(result['lost80'][i], 1 - after['detected_branch_count_80'])

    def test_independent_blocks_and_tied_nearest(self):
        y = np.zeros((6, 6, 14), bool)
        y[3, 3, 3:12] = True
        v = y.copy()
        v[3, 3, [3, 7]] = False
        # Removing either neighbour still leaves a reference point at distance 1.
        c = candidates(v, [[(3, 3, 8)], [(3, 3, 6)]])
        result = targets(y, v, np.ones(3), self.direction, c)
        np.testing.assert_array_equal(result['surface'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
