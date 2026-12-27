"""Synthetic verification of the optional three-arm comparison."""
import tempfile
import unittest
from pathlib import Path
from h23run.common import table,write
from h23run.report import STEPS,IDS,METRICS
from compare_h123 import compare


class Comparison(unittest.TestCase):
    def test_completed_and_wrong_start(self):
        with tempfile.TemporaryDirectory() as d:
            job=Path(d)/'new'
            h1=Path(d)/'old'
            for name in ('H1','H2','H3'):
                f=(h1 if name=='H1' else job)/name
                c=dict(arm=name,seed=2026,final=10000,demo=False,signature='fake'+name,teacher_sha256='same')
                write(f/'config.json',c);write(f/'complete.json',c)
                write(f/'selected.json',dict(c,step=2000))
                for s in (0,*STEPS):
                    values={k:50. for k in METRICS}
                    values['dice']=87.6 if not s else 88.1
                    table(f/f'val_{s:05d}.csv',[dict(case=i,**values) for i in IDS])
            before=(h1/'H1'/'selected.json').read_bytes()
            self.assertIn('超过 88%',compare(job,h1).read_text(encoding='utf-8'))
            self.assertEqual((h1/'H1'/'selected.json').read_bytes(),before)
            write(f/'config.json',dict(c,teacher_sha256='different'))
            write(f/'selected.json',dict(c,teacher_sha256='different',step=2000))
            with self.assertRaisesRegex(ValueError,'same V90k'):compare(job,h1)
            write(f/'config.json',dict(c,demo=True))
            with self.assertRaisesRegex(ValueError,'demo'):compare(job,h1)

if __name__=='__main__':unittest.main()
