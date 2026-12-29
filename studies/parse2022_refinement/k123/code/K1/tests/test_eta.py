"""Timing estimate fixtures. No training data or GPU access."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from eta import describe, estimate, STEPS


class ETATests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.put("config.json", arm="K1", demo=False, final=10000)
        self.put("teacher_cost.json", seconds=5432)
        self.put("cache_timing_1.json", seconds=39)
        self.put("cache_timing_2.json", seconds=4)

    def put(self, filename, **obj):
        (self.dir/filename).write_text(json.dumps(obj), encoding="utf-8")

    def train(self, step, times):
        self.put("status.json", step=step)
        with (self.dir/"training.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step", "seconds"])
            for idx, seconds in enumerate(times,1):
                writer.writerow([idx*500, seconds])

    def val(self, step, seconds, cases=16):
        self.put(f"timing_{step:05d}.json",step=step,seconds=seconds)
        if step:
            (self.dir/f"val_{step:05d}.csv").write_text(
                "case\n"+"".join(f"V{i+1:02d}\n" for i in range(cases)), encoding="utf-8")

    def test_no_extrapolation_before_500(self):
        self.put("teacher_cost.json", seconds=None)
        self.train(475, [])
        self.val(0, 400)
        a = estimate(self.dir)
        self.assertIsNone(a["teacher_generation_s"])
        self.assertIsNone(a["train_s_per_step"])
        self.assertIsNone(a["eta_next_validation_s"])
        self.assertIsNone(a["eta_final_10000_s"])
        self.assertIn("无法预测", describe(a))
        self.assertIn("500 步", describe(a))

    def test_uses_last_logged_progress_and_initial_estimate(self):
        self.train(725, [1000])
        self.assertIsNone(estimate(self.dir)["eta_first_2000_s"])
        self.val(0, 400)
        a = estimate(self.dir)
        self.assertEqual(a["train_cache_projection_s"],43.)
        self.assertEqual(a["teacher_generation_s"],5432.)
        self.assertEqual(a["validation_basis"], "half_initial_replay")
        self.assertEqual(a["eta_first_2000_s"], (2000-725)*2+200)
        self.assertEqual(a["eta_final_10000_s"], (10000-725)*2+5*200)

    def test_real_timing_supersedes_initial(self):
        self.train(4625, [900]*5+[500,1000,1500,2000])
        self.val(0, 400)
        self.val(2000, 130)
        self.val(4000, 110)
        a = estimate(self.dir)
        self.assertEqual(a["train_s_per_step"], 2.5)
        self.assertEqual(a["validation_s"], 120.)
        self.assertEqual(a["eta_first_2000_s"], 0.)
        self.assertEqual(a["next_validation_step"], 6000)
        self.assertEqual(a["eta_next_validation_s"], (6000-4625)*2.5+120)
        self.assertEqual(a["eta_final_10000_s"], (10000-4625)*2.5+3*120)

    def test_pending_and_complete(self):
        self.train(10000, [500]*20)
        for step in STEPS[:-1]:
            self.val(step,90)
        a = estimate(self.dir)
        self.assertTrue(a["awaiting_validation"])
        self.assertEqual(a["eta_final_10000_s"], 90.)
        self.val(10000, 95)
        a = estimate(self.dir)
        self.assertIsNone(a["eta_next_validation_s"])
        self.assertEqual(a["eta_final_10000_s"],0.)
        self.assertIn("均已生成",describe(a))

    def test_bad_inputs(self):
        self.train(2000,[500]*4)
        self.val(2000, 40, cases=15)
        with self.assertRaises(ValueError):
            estimate(self.dir)
        self.val(2000, 40)
        self.train(2000,[500,500,500,float("nan")])
        with self.assertRaises(ValueError):
            estimate(self.dir)
        self.train(2000,[500]*4)
        for arm,demo in [("K1",True),("Vmatch",False)]:
            self.put("config.json",arm=arm,demo=demo)
            with self.assertRaises(ValueError):
                estimate(self.dir)
