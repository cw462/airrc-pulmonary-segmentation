"""H1 reporting tests. Run with python -B test_report.py. Only temporary synthetic data."""
import csv
from pathlib import Path
import tempfile
import unittest

from h1run.report import CORE, IDS, METRICS, STEPS, generate


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def put(self, step, dice=87.6, bdr=81., hd=3.5, special=None, ids=IDS, cols=METRICS):
        with (self.root/f"val_{step:05d}.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=["case",*cols,"private_path"])
            writer.writeheader()
            for code in ids:
                i=int(code[1:])-1
                data=dict(dice=dice if special is None or i else special,
                          bdr80=bdr,hd95=hd,cldice=86,nsd=90,tsens=86,tprec=87,
                          fp_ml=(10 if i<7 else 5)+float(step==2000),fn_ml=8,
                          longest_gap_mm=3.,missed_length_mm=200.,gaps_ge3mm=9)
                writer.writerow(dict(case=code,private_path="do_not_export",**{m:data[m] for m in cols}))

    def rows(self,name="selection"):
        with (self.root/"report"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))

    def test_complete(self):
        self.put(0)
        for step in STEPS:
            self.put(step,dice=88.20001 if step in (4000,6000) else 88.2,hd=3.4,ids=IDS[::-1])
        self.put(500,dice=97.9)
        page=generate(self.root)
        chosen=self.rows()[0]
        self.assertEqual((chosen["status"],chosen["selected_step"],chosen["fixed_final_step"]),
                         ("target","4000","10000"))
        self.assertIn("固定终点",page.read_text(encoding="utf-8"))
        self.assertEqual(len(self.rows("paired")),5*12)
        self.assertEqual(len(self.rows("case_deltas")),5*12*16)
        self.assertEqual(len(self.rows("validation")),6)
        hd=next(r for r in self.rows("paired") if r["metric"]=="hd95")
        self.assertEqual((hd["improved"],hd["declined"]),("16","0"))
        self.assertAlmostEqual(float(hd["lo95"]),-.1)
        self.assertAlmostEqual(float(hd["hi95"]),-.1)
        fp=next(r for r in self.rows("direction_groups") if r["stratum"]=="FP>FN")
        self.assertEqual((fp["n"],fp["fp_increased"]),("7","7"))
        self.assertEqual(self.rows("case_deltas")[0]["case"],"V01")
        for p in page.parent.iterdir():
            self.assertNotIn("do_not_export",p.read_text(encoding="utf-8"))

    def test_rejected_best_and_loo(self):
        self.put(0)
        for step in STEPS:
            self.put(step,87.61)
        self.put(4000,dice=87.6,special=91.6,bdr=80.99,ids=IDS[::-1])
        md=generate(self.root).read_text(encoding="utf-8")
        c=self.rows()[0]
        self.assertEqual(c["status"],"stop")
        self.assertEqual(c["selected_step"],"4000")
        self.assertAlmostEqual(float(c["min_loo_dice_pp"]),0.)
        self.assertIn("含零",md)
        self.assertIn("去掉一例",md)
        self.put(4000,dice=88.)
        generate(self.root)
        self.assertEqual(self.rows()[0]["status"],"progress")
        self.put(4000,dice=93.,hd=4.)
        generate(self.root)
        self.assertEqual(self.rows()[0]["status"],"stop")

    def test_missing(self):
        generate(self.root)
        self.assertEqual(self.rows()[0]["status"],"incomplete")
        self.assertEqual(self.rows("paired"),[])
        for step in STEPS:
            self.put(step)
        generate(self.root)
        self.assertEqual(self.rows()[0]["missing_steps"],"0")
        self.assertEqual(self.rows("paired"),[])
        self.put(0)
        (self.root/"val_04000.csv").unlink()
        generate(self.root)
        self.assertEqual(self.rows()[0]["selected_step"],"")
        self.assertEqual(self.rows()[0]["missing_steps"],"4000")
        self.assertEqual(len(self.rows("paired")),4*12)

    def test_corruption(self):
        self.put(0)
        self.put(2000)
        page=generate(self.root)
        before=page.read_bytes()
        for kw in ({"ids":IDS[:-1]}, {"ids":IDS[:-1]+("V01",)},
                   {"dice":float('nan')},{"bdr":.81},{"hd":-1.},{"cols":CORE}):
            self.put(2000,**kw)
            with self.assertRaises(ValueError):
                generate(self.root)
            self.assertEqual(page.read_bytes(),before)

    def test_demo(self):
        for step in (0,1,2):
            self.put(step,cols=CORE)
        page=generate(self.root,demo=True)
        self.assertEqual(self.rows()[0]["status"],"demo")
        self.assertIn("合成演练",page.read_text(encoding="utf-8"))
        self.assertEqual(len(self.rows("paired")),6)


if __name__=="__main__":
    unittest.main()
