"""Smoke tests: python test_report.py (no model or dataset required)."""
import csv
from pathlib import Path
import tempfile
import unittest

from parse_run.report import generate, COMMON, EARLY, IDS


class ReportTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root=Path(scratch.name)
        for arm in ("F2plus","G1"):
            (self.root/arm).mkdir()
            self.write(arm,0,dice=87.5,hd=3.4+(arm=="G1")*.1)

    def write(self,arm,step,dice=88.,bdr=81.,hd=3.4,ids=IDS,amend=None):
        with (self.root/arm/f"val_{step:05d}.csv").open("w",newline="",encoding="utf-8") as h:
            writer=csv.writer(h)
            writer.writerow(["case","dice","bdr80","hd95","fp_ml","private_note"])
            for code in (reversed(ids) if step else ids):
                row=[code,dice,bdr,hd,10.,"do_not_copy"]
                if amend is not None: amend(row)
                writer.writerow(row)

    def rows(self,name="selection"):
        with (self.root/"report"/(name+".csv")).open(encoding="utf-8-sig",newline="") as h:
            return list(csv.DictReader(h))

    def test_tie_threshold_direction(self):
        for s in (1,2):
            self.write("F2plus",s)
            self.write("G1",s,dice=88.001,hd=3.5000001 if s==1 else 3.3)
        md=generate(self.root,final_step=2)
        a,b=self.rows()
        self.assertEqual((a["selected_step"],a["status"]),("1","progress"))
        self.assertEqual((b["selected_step"],b["status"]),("1","stop"))
        self.assertEqual(a["target_pass"],"0")
        gaps=[r for r in self.rows("baseline") if r["metric"]=="hd95"]
        self.assertAlmostEqual(float(gaps[0]["max_abs_case_diff"]),.1)
        data=[r for r in self.rows("paired") if r["metric"]=="hd95" and r["arm"]=="G1"]
        self.assertEqual([r["declined"] for r in data],["16","0"])
        self.assertEqual(data[1]["improved"],"16")
        self.assertIn("合成测试",md.read_text(encoding="utf-8"))
        for f in (self.root/"report").iterdir():
            self.assertNotIn("do_not_copy",f.read_text(encoding="utf-8-sig"))

    def test_missing_and_paired(self):
        def one(row):
            if row[0]=="V09":
                row[1]+=1
                row[3]+=1
        self.write("F2plus",1,dice=87.5,amend=one)
        self.write("G1",1,dice=88.5)
        self.write("G1",2,dice=88.5000001)
        generate(self.root,final_step=2)
        a,b=self.rows()
        self.assertEqual((a["selected_step"],a["missing_steps"]),("","2"))
        self.assertEqual((b["selected_step"],b["status"]),("2","target"))
        data=[r for r in self.rows("paired") if r["arm"]=="F2plus"]
        self.assertEqual(float(data[0]["min_loo_delta"]),0.)
        self.assertEqual(float(data[0]["lo95"]),0.)
        self.assertEqual(data[2]["worst_case"],"V09")
        before=(self.root/"report"/"REPORT.md").read_bytes()
        self.write("F2plus",2,ids=IDS[:-1])
        with self.assertRaises(ValueError): generate(self.root,final_step=2)
        self.assertEqual((self.root/"report"/"REPORT.md").read_bytes(),before)
        self.write("F2plus",2,ids=IDS[:-1]+("V01",))
        with self.assertRaises(ValueError): generate(self.root,final_step=2)
        self.write("F2plus",2,dice=.9)
        with self.assertRaises(ValueError): generate(self.root,final_step=2)

    def test_early_exploration_not_primary(self):
        for step in sorted(set(COMMON+EARLY)):
            self.write("F2plus",step,dice=(94. if step==500 else 88.3 if step==4000 else 87.8))
        out=generate(self.root)
        a,b=self.rows()
        self.assertEqual((a["selected_step"],a["exploratory_step"],a["fixed_final_step"]),("4000","500","10000"))
        self.assertEqual(b["status"],"incomplete")
        text=out.read_text(encoding="utf-8")
        self.assertIn("固定终点",text)
        self.assertIn("早期探索最佳",text)
        self.assertNotIn("合成测试",text)
        (self.root/"F2plus"/"val_00500.csv").unlink()
        generate(self.root)
        self.assertEqual(self.rows()[0]["selected_step"],"")


    def test_g1d_exploratory_with_own_choice_and_shared_baseline(self):
        for s in sorted(set(COMMON+EARLY)):
            self.write("F2plus",s,dice=87.6)
        for s in COMMON:
            self.write("G1",s,dice=87.9 if s==4000 else 87.7)
        previous=generate(self.root).read_text(encoding="utf-8").splitlines()[2]
        primary=self.rows()
        self.assertEqual(len(primary),2)
        self.assertFalse((self.root/"report"/"g1d_vs_g1.csv").exists())
        (self.root/"G1D").mkdir()
        for s in COMMON[:-1]:
            self.write("G1D",s,dice=88.7 if s==2000 else 88.2)
        generate(self.root)
        self.assertEqual(self.rows()[:2],primary)
        self.assertEqual(self.rows()[2]["status"],"incomplete")
        self.assertFalse(any(r["comparison"]=="selected" for r in self.rows("g1d_vs_g1")))
        self.write("G1D",10000,dice=88.5)
        md=generate(self.root).read_text(encoding="utf-8")
        self.assertEqual(md.splitlines()[2],previous)
        self.assertIn("旁路读出",md)
        self.assertEqual(self.rows()[:2],primary)
        d=self.rows()[2]
        self.assertEqual((d["arm"],d["selected_step"],d["status"]),("G1D","2000","target"))
        self.assertAlmostEqual(float(d["delta_hd95_mm"]),-.1)
        data=[r for r in self.rows("g1d_vs_g1") if r["metric"]=="dice"]
        self.assertEqual(len(data),6)
        self.assertAlmostEqual(float(data[0]["delta"]),1.)
        self.assertEqual((data[-1]["comparison"], data[-1]["reference_step"]),("selected","4000"))
        self.assertAlmostEqual(float(data[-1]["delta"]),.8)
        self.write("G1D",0,dice=87.5,hd=3.5)
        generate(self.root)
        self.write("G1D",0,dice=89.)
        with self.assertRaisesRegex(ValueError,"original G1 baseline"):
            generate(self.root)

    def test_g1d_smoke(self):
        (self.root/"G1D").mkdir()
        for arm in ("F2plus","G1","G1D"):
            for s in (1,2):
                self.write(arm,s,dice=88.1)
        generate(self.root,final_step=2)
        self.assertEqual(self.rows()[2]["selected_step"],"1")
        self.assertEqual(sum(r["metric"]=="bdr80" for r in self.rows("g1d_vs_g1")),3)


if __name__=="__main__":
    unittest.main()
