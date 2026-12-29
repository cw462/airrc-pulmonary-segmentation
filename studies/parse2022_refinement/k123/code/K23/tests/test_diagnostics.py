import unittest
import numpy as np
from k23.regions import wall_ceiling,transitions


class DiagnosticTests(unittest.TestCase):
    def test_ceiling_and_direction(self):
        v=np.zeros((9,9,9),dtype=bool)
        v[2:7,2:7,2:7]=True
        gt=v.copy()
        gt[1,3,4]=gt[0,1,1]=True
        gt[6,2,2]=gt[4,4,4]=False
        def axis(a):
            return np.array([[4,4,4]])
        r=wall_ceiling(gt,v,(1.,1.,1.),axis)
        self.assertEqual([r[k] for k in ['fixable_fp','fixable_fn','locked_fp','locked_fn','axis_fp']],[1]*5)
        best=v.copy()
        best[6,2,2]=False
        best[1,3,4]=True
        self.assertAlmostEqual(r['oracle_upper_dice'],100*124/125)
        changes=transitions(gt,v,best,(1.,1.,1.))
        self.assertAlmostEqual(r['room_pp'],sum(q['dice_contribution_pp'] for q in changes))
