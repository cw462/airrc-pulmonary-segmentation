"""ETA must be based on measured training blocks and whole-case validation."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

script = Path(__file__).resolve().parents[1]/'eta.py'
spec = importlib.util.spec_from_file_location('k23_eta', script)
eta = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eta)


class EtaTests(unittest.TestCase):
    def put(self, name, **data):
        (self.root/name).write_text(json.dumps(data), encoding='utf8')

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.put('config.json', arm='K2', demo=False, final=10000)

    def train(self, durations):
        csv = 'step,seconds\n' + ''.join(f'{500*i},{t}\n' for i, t in enumerate(durations, 1))
        (self.root/'training.csv').write_text(csv, encoding='utf8')

    def validate(self, step, duration, n=16):
        csv = 'case\n' + ''.join(f'V{i:02d}\n' for i in range(1, n+1))
        (self.root/f'val_{step:05d}.csv').write_text(csv, encoding='utf8')
        self.put(f'timing_{step:05d}.json', step=step, seconds=duration)

    def test_no_block_or_validation_speed_extrapolated(self):
        self.put('status.json', step=350, arm='K2')
        self.validate(0, 400)
        data = eta.estimate(self.root)
        self.assertIsNone(data['train_s_per_step'])
        self.assertIsNone(data['eta_next_start_s'])
        self.assertIsNone(data['eta_final_10000_s'])
        self.assertIn('暂不外推', eta.describe(data))
        self.train([100])
        data = eta.estimate(self.root)
        self.assertEqual(data['eta_next_start_s'], 300)
        self.assertIsNone(data['eta_next_validation_s'])
        self.assertIsNone(data['validation_s'])

    def test_medians_exclude_offline_and_uncommitted(self):
        self.put('config.json', arm='K3', demo=False)
        self.train([900]*4 + [50, 125, 75, 100, 999])
        self.put('status.json', arm='K3', step=4600)
        self.validate(0, 9999)
        self.validate(2000, 60)
        self.validate(4000, 100)
        self.put('timing_06000.json', step=6000, seconds=999)
        self.put('teacher_cost.json', seconds=999)
        self.put('cache_timing_001.json', seconds=999)
        data = eta.estimate(self.root)
        self.assertEqual(data['arm'], 'K3')
        self.assertEqual(data['validation_s'], 80)
        self.assertEqual(data['completed_block_step'], 4500)
        self.assertEqual(data['next_validation_step'], 6000)
        self.assertAlmostEqual(data['eta_next_validation_s'], 1400*.225 + 80)
        self.assertAlmostEqual(data['eta_final_10000_s'], 5400*.225 + 240)

    def test_final_validation_in_progress_and_done(self):
        self.train([400]*20)
        for step in eta.STEPS[:-1]:
            self.validate(step, 200)
        data = eta.estimate(self.root)
        self.assertTrue(data['awaiting_validation'])
        self.assertEqual(data['eta_next_start_s'], 0)
        self.assertEqual(data['eta_final_10000_s'], 200)
        self.validate(10000, 210)
        data = eta.estimate(self.root)
        self.assertIsNone(data['eta_next_validation_s'])
        self.assertEqual(data['eta_final_10000_s'], 0)

    def test_inconsistent_rows_rejected(self):
        self.train([100]*4)
        self.validate(2000, 90, n=15)
        with self.assertRaises(ValueError):
            eta.estimate(self.root)
        self.validate(2000, 90)
        self.train([100, 100, 100, 'nan'])
        with self.assertRaises(ValueError):
            eta.estimate(self.root)

    def test_reject_demo_and_support_k1_cli(self):
        self.put('config.json', arm='K2', demo=True, final=2)
        with self.assertRaises(ValueError):
            eta.estimate(self.root)
        self.put('config.json', arm='K1', demo=False, final=10000)
        self.train([100]*4)
        self.validate(2000, 90)
        text = subprocess.check_output([sys.executable, '-B', str(script), '--run', str(self.root)],
                                       encoding='utf8')
        self.assertIn('K1', text)
        self.assertIn('+4,000 步整例结果约 0 小时 8 分 10 秒', text)


if __name__ == '__main__':
    unittest.main()
