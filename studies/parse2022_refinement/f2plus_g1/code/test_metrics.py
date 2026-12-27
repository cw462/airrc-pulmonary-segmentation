"""CPU tests of native-grid PARSE scoring, no real cases required."""
import unittest
from types import SimpleNamespace

import numpy as np

from parse_run.metrics import REQUIRED, score_case, score_with_site


class NativeGrid(unittest.TestCase):
    def setUp(self):
        self.spacing = (2., 1., .5)
        self.ids = np.zeros((9, 9, 13), dtype=np.int32)
        self.ids[2, 3, 2:7] = 17
        self.ids[6, 5, 2:7] = 50103
        self.g = self.ids > 0
        self.p = self.g.copy()
        self.p[2, 3, 2] = 0
        self.p[6, 5, 2:4] = 0
        self.p[2, 3, 7:9] = 1

    def test_exact_and_inclusive_80(self):
        exact = score_case(self.g, self.g, self.spacing, self.ids)
        for m in ("dice", "cldice", "tprec", "tsens", "nsd", "bdr80"):
            self.assertAlmostEqual(exact[m], 100.)
        self.assertEqual(exact["hd95"], 0.)
        val = score_case(self.p, self.g, self.spacing, self.ids)
        self.assertEqual(val["bdr80"], 50.)  # 4/5 counts, 3/5 does not
        self.assertAlmostEqual(val["dice"], 200.*7/19)
        self.assertAlmostEqual(val["tsens"], 70.)
        self.assertAlmostEqual(val["tprec"], 100.*7/9)
        self.assertAlmostEqual(val["fp_ml"], .002)
        self.assertAlmostEqual(val["fn_ml"], .003)

    def test_shift_respects_mm(self):
        near = score_case(np.roll(self.g, 1, axis=2), self.g, self.spacing, self.ids)
        far = score_case(np.roll(self.g, 1, axis=0), self.g, self.spacing, self.ids)
        self.assertAlmostEqual(near["nsd"], 100.)
        self.assertLess(far["nsd"], near["nsd"])
        self.assertLess(near["hd95"], far["hd95"])

    def test_validation_and_site(self):
        def score(site):
            return score_with_site(self.p, self.g, self.spacing, "V04", site)
        with self.assertRaises(RuntimeError): score(None)
        seen=[]
        def ids(case):
            seen.append(case)
            return self.ids
        truth=score(SimpleNamespace(branch_ids=ids))
        self.assertEqual(seen,["V04"])
        site=SimpleNamespace(score_case=lambda *args:dict(**truth,gaps_ge3mm=3,private_note="never"),
                             branch_ids=lambda k:self.fail("Site evaluator must take precedence"))
        self.assertEqual(set(score(site)),set(REQUIRED)|{"gaps_ge3mm"})
        for v in (truth["dice"]/100,truth["dice"]+1):
            with self.assertRaisesRegex(ValueError,"Dice mismatch"):
                score(SimpleNamespace(score_case=lambda *args:dict(truth,dice=v)))
        for bad in (np.zeros_like(self.ids), -self.ids, self.ids[0], self.ids.astype(float)):
            with self.assertRaises(ValueError): score_case(self.p,self.g,self.spacing,bad)
        with self.assertRaises(ValueError): score_case(self.p*.9,self.g,self.spacing,self.ids)
        with self.assertRaises(ValueError): score_case(self.p,self.g,(.5,.7,0),self.ids)
        with self.assertRaises(ValueError): score_case(self.p,self.g[:1],self.spacing,self.ids)


if __name__ == "__main__":
    unittest.main()
