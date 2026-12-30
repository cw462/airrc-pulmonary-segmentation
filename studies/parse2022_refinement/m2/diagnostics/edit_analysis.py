"""Patient-weighted attribution of completed M2 edits. Reads only the 16 validation cases."""
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from k4_io import image, name, paths
from lrun.regions import near

ROOT = Path(os.environ["M2"])
COUNT_KEYS = ("fix_fn", "new_fp", "fix_fp", "new_fn")


def decisions(case, idx, a):
    yield "M2-A", a
    for step in range(2000, 10001, 2000):
        with np.load(ROOT / "pred" / f"{step:05d}" / (case + ".npz")) as f:
            if not np.array_equal(f["idx"], idx):
                raise ValueError("Misaligned candidate indices")
            yield f"M2-B_{step:05d}", f["take"]


def edits(mask, reference, base):
    add, drop = mask & ~base, mask & base
    return tuple(int(np.count_nonzero(x)) for x in
                 (add & reference, add & ~reference, drop & ~reference, drop & reference))


def contribution(counts, d0, final_den, ml):
    a, b, c, e = counts
    plus = 100 * ((2 - d0) * a - d0 * b) / final_den
    minus = 100 * (d0 * c - (2 - d0) * e) / final_den
    return dict(**dict(zip(COUNT_KEYS, counts)), delta_fp_ml=(b - c) * ml, delta_fn_ml=(e - a) * ml,
                add_pp=plus, delete_pp=minus, dice_pp=plus + minus)


def aggregate(rows):
    if len(rows) != 16:
        raise ValueError("Incomplete validation cohort")
    return {k: (sum if k in COUNT_KEYS else mean)(r[k] for r in rows) for k in rows[0]}


def main():
    regions, overlap, bounds = defaultdict(list), defaultdict(list), defaultdict(list)
    for i in range(64, 80):
        case = name(i)
        v, geo = image(paths(i)["v"])
        y, _ = image(paths(i)["gt"], geo)
        sp = np.asarray(geo[1][::-1])
        ml = float(np.prod(sp)) / 1000
        with np.load(ROOT / "features" / (case + ".npz")) as f:
            idx, base, rule = f["idx"], f["base"], f["a"]
        if not np.array_equal(base, v.ravel()[idx]):
            raise ValueError("M2 base differs from V90k")
        truth = y.ravel()[idx]
        close = near(y, idx, sp)
        tp = int(np.count_nonzero(y & v))
        den = int(np.count_nonzero(y) + np.count_nonzero(v))
        d0 = 2 * tp / den
        for method, take in decisions(case, idx, rule):
            a, b, c, e = edits(take, truth, base)
            final_den = den + a + b - c - e
            final_tp = tp + a - e

            def dice(remove_fp=0, restore_fn=0):
                return 200 * (final_tp + restore_fn) / (final_den - remove_fp + restore_fn)

            score = json.loads((ROOT / "scores" / method / (case + ".json")).read_text())
            if (tuple(score[k] for k in COUNT_KEYS) != (a, b, c, e)
                    or abs(dice() - score["dice"]) > 1e-8):
                raise ValueError("Edits disagree with measured per-case score")
            groups = {"all": take, "within_1p6mm": take & close, "beyond_1p6mm": take & ~close}
            for region, mask in groups.items():
                row = contribution(edits(mask, truth, base), d0, final_den, ml)
                regions[method, region].append(row)
            near_fp = regions[method, "within_1p6mm"][-1]["new_fp"]
            bounds[method].append(dict(measured=dice(), reject_near_fp_GT=dice(near_fp),
                                       reject_far_fp_GT=dice(b - near_fp), reject_all_new_fp_GT=dice(b),
                                       restore_all_new_fn_GT=dice(0, e),
                                       reject_far_fp_and_restore_all_new_fn_GT=dice(b - near_fp, e),
                                       correct_only_GT=dice(b, e)))
            if method == "M2-B_10000":
                for group, mask in (("both", take & rule), ("A_only", rule & ~take), ("B_only", take & ~rule)):
                    overlap[group].append(dict(zip(COUNT_KEYS, edits(mask, truth, base))))

    results = {"regions": [dict(method=m, region=r, n=16, **aggregate(rows))
                           for (m, r), rows in regions.items()],
               "dice_bounds": [dict(method=m, n=16, **aggregate(rows)) for m, rows in bounds.items()],
               "overlap": [dict(group=k, n=16, **aggregate(rows)) for k, rows in overlap.items()]}
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
