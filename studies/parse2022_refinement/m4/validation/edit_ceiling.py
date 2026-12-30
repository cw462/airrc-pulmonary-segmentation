"""Dice ceilings for subsets of the actual M4-B flips on the validation set."""
import csv
import json
from pathlib import Path
from statistics import fmean
import sys


def evaluate(rows):
    by_method = {r['method']: r for r in rows}
    v, b, f = (by_method[m] for m in ('V90k', 'M2-B', 'M4-final'))
    # The V to B change gives the physical volume of one voxel in this case.
    changes = [(b['new_fp'] - b['fix_fp'], b['fp_ml'] - v['fp_ml']),
               (b['new_fn'] - b['fix_fn'], b['fn_ml'] - v['fn_ml'])]
    count, volume = max(changes, key=lambda t: abs(t[0]))
    voxel = volume / count
    den = round((b['fp_ml'] + b['fn_ml']) / (voxel * (1 - b['dice'] / 100)))
    tp = round(b['dice'] * den / 200)

    def dice(removed_fp, added_tp, removed_tp=0, added_fp=0):
        return 200 * (tp + added_tp - removed_tp) / (den + added_tp + added_fp - removed_fp - removed_tp)

    drop, add = f['fp_removed'], f['tp_added']
    actual = dice(drop, add, f['tp_removed'], f['fp_added'])
    if abs(actual - f['dice']) > 1e-8 or abs(dice(0, 0) - b['dice']) > 1e-8:
        raise ValueError('Inconsistent action counts and mask scores')
    return {'M2-B': dice(0, 0), 'M4-B': actual,
            'oracle_drop_only': dice(drop, 0), 'oracle_add_only': dice(0, add),
            'oracle_subset_of_M4_flips': dice(drop, add)}


if __name__ == '__main__':
    src = Path(sys.argv[1])
    cohort = [evaluate(json.loads((src / f'Final_V{i:02d}.json').read_text(encoding='utf-8')))
              for i in range(1, 17)]
    with Path(__file__).with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scenario', 'n', 'dice_pct'])
        for key in cohort[0]:
            writer.writerow([key, len(cohort), fmean(r[key] for r in cohort)])
