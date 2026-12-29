"""Temporary synthetic validation files. No real metrics, scans, weights or test cases."""
from pathlib import Path
import tempfile
import unittest

import compare as evaluate
from lrun import report
from lrun.common import schedule, signature, table, write


def fixture(path, arm, demo=False, legacy=False, mode='', offline=3.):
    path.mkdir()
    steps=schedule(demo)
    candidate=arm!='Vmatch'
    code=evaluate.current_code() if candidate else dict(evaluate.LEGACY if legacy else evaluate.J3)
    if mode=='worker':
        code['worker.py']='unrecognized'
    gpu='simulated-card-'+arm
    protocol='fixture-a' if mode!='protocol' else 'fixture-b'
    aug='paired_flip_gain_v1'
    teacher='fake' if mode!='teacher' else 'different'
    conf=dict(arm=arm,seed=2026,batch=2,local_mm=.8,step_fraction=.5,
              augmentation='wrong' if mode=='augmentation' else aug, teacher_sha256=teacher,
              source=signature((gpu,protocol)),demo=demo,final=steps[-1],protocol_id=protocol,code=code)
    if candidate:
        conf['native_source']='fixture-native'
    tag=signature(conf)
    write(path/'config.json',dict(**conf,device='GPU2' if mode=='card' else 'fixture',gpu_uuid=gpu,signature=tag))
    write(path/'complete.json',dict(signature=tag if mode!='signature' else 'other',demo=demo,final=steps[-1]))
    write(path/'selected.json',dict(arm=arm,teacher_sha256=teacher,signature=tag,demo=demo,
                                    step=steps[0] if candidate or mode=='selection' else steps[-1]))
    write(path/'identity.json',dict(teacher=teacher,cases=16,deterministic=True,
                                    different_voxels=int(mode=='identity'),device=gpu))
    write(path/'params.json',dict(trainable=10,inference=100,exclude='FAKE_LOCAL_NAME'))
    write(path/'cache_timing_1.json',dict(n=64,seconds=1))
    if candidate:
        write(path/'teacher_cost.json',dict(n=64,seconds=offline,teacher_sha256=teacher,
                                            source_id='fixture-native' if mode!='source' else 'mismatch'))
    block=1 if demo else 500
    table(path/'training.csv',[dict(step=i,seconds=2 if candidate else 1,peak_MiB=10)
                               for i in range(block,steps[-1]+1,block)])
    for s in (0,*steps):
        vals=[]
        increase=1.2 if candidate else s/steps[-1]*.5
        for i,c in enumerate(report.IDS):
            rec=dict.fromkeys(report.METRICS if candidate else report.LEGACY_METRICS,1.)
            rec.update(case=c,bdr80=81,dice=87+i*.01,hd95=3.2)
            if candidate:
                rec.update(hd_gt_to_pred=3.2 if i%2 else 1.,hd_pred_to_gt=1. if i%2 else 3.2)
            if s:
                rec['dice']+=increase
            elif mode=='baseline' and i==1:
                rec['dice']+=.01
            vals.append(rec)
        # CSV order is incidental. Always pair on case identifier.
        table(path/f'val_{s:05d}.csv',vals[::-1] if candidate and s else vals)
        write(path/f'timing_{s:05d}.json',dict(seconds=2))
        write(path/f'infer_{s}.json',dict(seconds=1,peak_MiB=10,n=16))
        if s and not demo:
            table(path/f'edit_regions_{s:05d}.csv',
                  [dict(case=c,step=s,region=r,fix_fn=2,new_fp=1,fix_fp=2,new_fn=1,
                        dice_contribution_pp=increase/2) for c in report.IDS
                   for r in ('within_1p6mm','beyond_1p6mm')])
            if candidate:
                table(path/f'actions_{s:05d}.csv',
                      [dict(case=c,step=s,n_add=20,n_drop=15,positive_add=15,positive_drop=12,
                            accepted_add=10,accepted_drop=8,added=6,removed=6) for c in report.IDS[::-1]])
            table(path/f'branch_flips_{s:05d}.csv',
                  [dict(case=c,step=s,n=100,lost=1,gained=1,lost_from_80_to_90=1,
                        lost_from_90_to_100=0) for c in report.IDS])


class ReportTests(unittest.TestCase):
    def test_selected_round_and_decomposition(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'M1'
            fixture(folder,'M1')
            path=report.generate(folder)
            self.assertIn('M1',path.read_text(encoding='utf-8'))
            self.assertNotIn('{ARM}',path.read_text(encoding='utf-8'))
            sel=evaluate.rows(path.parent/'selection.csv')[0]
            self.assertEqual(sel['selected_step'],'2000')
            self.assertEqual(sel['status'],'target')
            self.assertEqual(sel['fixed_final_step'],'10000')
            self.assertEqual(len(evaluate.rows(path.parent/'regions.csv')),10)
            self.assertEqual(len(evaluate.rows(path.parent/'branch_summary.csv')),5)
            act=evaluate.rows(path.parent/'action_summary.csv')
            self.assertEqual(len(act),5)
            self.assertEqual(int(act[0]['added']),16*6)
            self.assertAlmostEqual(float(act[0]['drop_precision']),2/3)
            self.assertEqual(int(act[0]['patients_removed']),16)
            cases=evaluate.rows(path.parent/'case_deltas.csv')
            self.assertEqual(len(cases),16*5*14)
            self.assertTrue(all(abs(float(row['delta'])-1.2)<1e-9 for row in cases if row['metric']=='dice'))
            # The group mean still agrees after these opposing errors.
            p=folder/'branch_flips_02000.csv'
            flips=evaluate.rows(p)
            flips[1]['gained']=0
            flips[2]['gained']=2
            table(p,flips)
            with self.assertRaisesRegex(ValueError,'bdr80'):
                report.generate(folder)

    def test_missing_no_fallback_and_invalid_patient(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'M1'
            fixture(folder,'M1',demo=True)
            final=folder/'val_00002.csv'
            vals=evaluate.rows(final)
            final.unlink()
            dest=report.generate(folder,True).parent
            sel=evaluate.rows(dest/'selection.csv')[0]
            self.assertEqual(sel['selected_step'],'')
            self.assertEqual(sel['status'],'incomplete')
            # Equal mean Dice in round 2 with better BDR80 must not override round 1.
            for row in vals:
                row['bdr80']=85
            table(final,vals)
            report.generate(folder,True)
            self.assertEqual(evaluate.rows(dest/'selection.csv')[0]['selected_step'],'1')
            vals[0]['case']=vals[1]['case']
            table(final,vals)
            with self.assertRaises(ValueError):
                report.generate(folder,True)

    def test_actions_require_per_patient_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'M1'
            fixture(folder,'M1')
            p=folder/'actions_02000.csv'
            data=evaluate.rows(p)
            data[0]['added']=5
            data[1]['added']=7
            table(p,data)
            with self.assertRaisesRegex(ValueError,'region edits'):
                report.generate(folder)
            data[0]['added']=data[1]['added']=6
            data[1]['accepted_drop']=5
            table(p,data)
            with self.assertRaisesRegex(ValueError,'action counts'):
                report.generate(folder)

    def test_empty_actions_no_false_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'M1'
            fixture(folder,'M1')
            p=folder/'actions_02000.csv'
            act=evaluate.rows(p)
            for r in act:
                r['removed']=0
            table(p,act)
            q=folder/'edit_regions_02000.csv'
            reg=evaluate.rows(q)
            for r in reg:
                r['fix_fp']=r['new_fn']=0
            table(q,reg)
            path=report.generate(folder)
            summary=evaluate.rows(path.parent/'action_summary.csv')[0]
            self.assertEqual(summary['drop_precision'],'')
            self.assertEqual(summary['patients_removed'],'0')


    def test_p95_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'M1'
            fixture(root,'M1')
            path=root/'val_00000.csv'
            data=evaluate.rows(path)
            data[0]['hd_pred_to_gt']=3.3
            table(path,data)
            with self.assertRaisesRegex(ValueError,'larger directed P95'):
                report.generate(root)
            for rec in data:
                for field in report.P95:
                    del rec[field]
            table(path,data)
            with self.assertRaisesRegex(ValueError,'lacks'):
                report.generate(root)

    def test_real_round_incomplete_no_new_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'M1'
            fixture(root,'M1')
            (root/'val_04000.csv').unlink()
            report_path=report.generate(root)
            md=report_path.read_text(encoding='utf8')
            self.assertIn('逐轮配对变化',md)
            self.assertIn('Δ预测→参考',md)
            self.assertIn('缺少步数为 4000',md)
            sel=evaluate.rows(report_path.parent/'selection.csv')[0]
            self.assertEqual(sel['selected_step'],'')
            self.assertEqual(sel['fixed_final_step'],'10000')

    def test_guardrails_do_not_override_maximum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'M1'
            fixture(root,'M1')
            path=root/'val_02000.csv'
            data=evaluate.rows(path)
            data[0]['hd95']=data[0]['hd_gt_to_pred']=5.
            table(path,data)
            report_path=report.generate(root)
            sel=evaluate.rows(report_path.parent/'selection.csv')[0]
            self.assertEqual(sel['status'],'stop')
            self.assertEqual(sel['selected_step'],'2000')
            self.assertEqual(sel['target_pass'],'0')
