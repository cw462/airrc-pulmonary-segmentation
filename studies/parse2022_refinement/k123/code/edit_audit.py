"""Post-hoc Dice diagnostics from archived validation edit counts, with no image access."""
from pathlib import Path
import argparse
import csv
import statistics


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def audit(k1, folder, step):
    """Use the same 16 reference predictions for all arms. Counts are native voxels."""
    baseline = {r['case']: float(r['dice']) for r in rows(k1 / 'val_00000.csv')}
    counts = {r['case']: (int(r['original_fp']), int(r['original_fn']))
              for r in rows(k1 / 'proposal_audit_04000.csv')}
    actual = {r['case']: float(r['dice']) for r in rows(folder / f'val_{step:05d}.csv')}
    edits = rows(folder / f'edit_regions_{step:05d}.csv')
    assert len(baseline) == 16 and baseline.keys() == counts.keys() == actual.keys()
    results = []
    for key, dice in baseline.items():
        fp, fn = counts[key]
        tp = round((fp + fn) * dice / (2 * (100 - dice)))
        case = [r for r in edits if r['case'] == key]
        assert len(case) == 2 and {r['region'] for r in case} == {'within_1p6mm', 'beyond_1p6mm'}
        a, b, c, e = [sum(int(r[k]) for r in case) for k in ('fix_fn', 'new_fp', 'fix_fp', 'new_fn')]
        far = next(int(r['new_fp']) for r in case if r['region'] == 'beyond_1p6mm')

        def score(recovered, added_fp, removed_fp, lost):
            num = 2 * (tp + recovered - lost)
            return 100 * num / (num + fp + added_fp - removed_fp + fn - recovered + lost)

        measured = score(a, b, c, e)
        assert abs(score(0, 0, 0, 0) - dice) < 1e-8 and abs(measured - actual[key]) < 1e-8
        results.append(dict(measured=measured,
                            keep_additions_only=score(a, b, 0, 0),
                            reject_far_new_fp_GT=score(a, b - far, c, e),
                            reject_all_new_fp_GT=score(a, 0, c, e),
                            retain_correct_edits_GT=score(a, 0, c, 0)))
    return {k: statistics.mean(r[k] for r in results) for k in results[0]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs=3, help='K1, K2 and K3 result directories')
    args = parser.parse_args()
    for i, directory in enumerate(args.folders, 1):
        for s in range(2000, 10001, 2000):
            print(f'K{i}', s, audit(args.folders[0], directory, s))
