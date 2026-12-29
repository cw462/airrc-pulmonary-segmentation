from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
import zipfile

import compare as evaluate
from lrun import report
try:
    from .test_report import fixture
except ImportError:
    from test_report import fixture

class ComparisonTests(unittest.TestCase):
    def test_old_and_new_protocol_and_archives(self):
        for arm,demo,legacy in (('M1',False,True),('M1',False,False),('M1',True,True),('M1',True,False)):
            with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                j,c,o=[Path(tmp)/s for s in (arm,'Vmatch','summary')]
                fixture(j,arm,demo)
                fixture(c,'Vmatch',demo,legacy)
                if not demo:
                    path=report.generate(j)
                    self.assertIn(arm,path.read_text(encoding='utf-8'))
                tab=evaluate.compare(j,c,o,demo)
                self.assertEqual(tab['action'],'synthetic' if demo else 'confirm')
                self.assertAlmostEqual(tab['d_dice_ctrl_best'],.7)
                self.assertGreater(tab['d_dice_ctrl_same'],tab['d_dice_ctrl_best'])
                r=evaluate.rows(o/'paired.csv')
                self.assertEqual({x['contrast'] for x in r},{'fixed','selected','own_best','same_step','time_cap'})
                protocol=evaluate.load(o/'protocol.json')
                self.assertFalse(protocol['sampling_matched'])
                self.assertTrue(protocol['crop_sampling_matched'])
                self.assertEqual(protocol['shared_metrics'],list(report.LEGACY_METRICS))
                self.assertFalse([x for x in r if x['control']=='Vmatch' and x['metric'] in report.P95])
                self.assertTrue([x for x in r if x['control']=='V90k' and x['arm']=='M1' and x['metric'] in report.P95])
                self.assertTrue(protocol['extra_sparse_point_sampling'])
                if not demo:
                    self.assertEqual(protocol['times'][arm]['10000'],44)
                    self.assertEqual(protocol['last_under_cap'][arm],4000)
                with zipfile.ZipFile(o/('SYNTHETIC_ONLY.zip' if demo else f'PARSE2022_{arm}_val16.zip')) as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(set(z.namelist()),{'cost.csv','screen.csv','protocol.json','patients.csv',
                                                         'COMPARE.md','paired.csv'} | (set() if demo else {
                                                         'regions.csv','branch_summary.csv','action_summary.csv'}))
                    self.assertNotIn(b'FAKE_LOCAL_NAME',z.read('cost.csv'))
                with self.assertRaises(ValueError):
                    evaluate.compare(j,c,o,not demo)

    def test_unknown_time_excludes_timed_claim(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            j,c,o=[Path(tmp)/s for s in ('M1','Vmatch','summary')]
            fixture(j,'M1',offline=None)
            fixture(c,'Vmatch')
            evaluate.compare(j,c,o)
            self.assertFalse(evaluate.load(o/'protocol.json')['time_cap_evaluable'])
            self.assertNotIn('time_cap',{row['contrast'] for row in evaluate.rows(o/'paired.csv')})
            self.assertEqual(evaluate.rows(o/'cost.csv')[0]['teacher_s'],'unknown')

    def test_incompatible_data_is_rejected(self):
        for mode in ('card','worker','baseline','protocol','teacher','signature','identity','selection','augmentation'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                j,c,o=[Path(tmp)/s for s in ('M1','Vmatch','summary')]
                fixture(j,'M1')
                fixture(c,'Vmatch',legacy=True,mode=mode)
                with self.assertRaises(ValueError):
                    evaluate.compare(j,c,o)
                self.assertFalse(o.exists())

    def test_native_cache_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            j,c,o=[Path(tmp)/s for s in ('M1','Vmatch','summary')]
            fixture(j,'M1',mode='source')
            fixture(c,'Vmatch')
            with self.assertRaisesRegex(ValueError,'prediction cache'):
                evaluate.compare(j,c,o)
            self.assertFalse(o.exists())
