"""Aggregate paired PARSE2022 validation scores and branch changes."""
import csv
import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean

import numpy as np


def patient(m3, m4, case):
    def load(path):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if any(r["case"] != case for r in rows):
            raise ValueError("Mismatched validation pair")
        return {r["method"]: r for r in rows}

    a = load(m3 / "scores" / f"path_{case}.json")
    b = load(m4 / "scores" / f"Final_{case}.json")
    return {**b, "M3-B": a["M3-B"]}


def paired(cases, units):
    n = len(cases)
    draws = np.random.default_rng(2026).integers(n, size=(10000, n))
    for key, unit in units.items():
        current = np.array([c["M4-final"][key] for c in cases])
        control = np.array([c["M3-B"][key] for c in cases])
        delta = current - control
        gain = delta if unit == "pp" else -delta
        lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        yield dict(n=n, method="M4-B", control="M3-B", metric=key, delta_unit=unit,
                   mean=fmean(current), control_mean=fmean(control), delta=fmean(delta),
                   lo95=lo, hi95=hi, improved=sum(gain > 0), tied=sum(gain == 0),
                   declined=sum(gain < 0))


def dice_terms(m, ref):
    # The reference volume is fixed, so the change in TP is minus the change in FN.
    denominator = (m["fp_ml"] + m["fn_ml"]) / (1 - m["dice"] / 100)
    fp = -ref["dice"] * (m["fp_ml"] - ref["fp_ml"]) / denominator
    fn = -(200 - ref["dice"]) * (m["fn_ml"] - ref["fn_ml"]) / denominator
    fixed_tp = m["dice"] * denominator / (denominator + ref["fp_ml"] - m["fp_ml"])
    return fp, fn, fixed_tp


def group(name, cases):
    m4 = [c["M4-final"] for c in cases]
    row = dict(group=name, n=len(cases))
    for key in ("fp_added", "tp_added", "fp_removed", "tp_removed", "skel_gained", "skel_lost"):
        row[key] = sum(m[key] for m in m4)

    def ids(method, key):
        return {(i, b) for i, c in enumerate(cases) for b in c[method][key + "_ids"]}

    restored = ids("M2-B", "b_gained_kept")
    extra = ids("M4-final", "b_branches_gained")
    row.update(m2_gained=len(restored),
               m3_kept=len(restored & ids("M3-B", "b_gained_kept")),
               m4_kept=len(restored & ids("M4-final", "b_gained_kept")),
               m4_lost_vs_m2=len(ids("M4-final", "b_branches_lost")),
               m4_extra=len(extra), m2_lost_vs_v=len(ids("V90k", "b_branches_gained")),
               m4_recovered_v=len(extra & ids("V90k", "b_branches_gained")))
    for label, method in (("v", "V90k"), ("m2", "M2-B"), ("m3", "M3-B")):
        refs = [c[method] for c in cases]
        for k in ("fp_ml", "fn_ml", "dice", "hd95"):
            diff = [m[k] - r[k] for m, r in zip(m4, refs)]
            row[f"delta_{k}_vs_{label}"] = fmean(diff)
            if k in ("dice", "hd95"):
                row[f"{k}_worse_vs_{label}"] = sum(x > 0 if k == "hd95" else x < 0 for x in diff)
        fp, fn, fixed_tp = zip(*(dice_terms(m, r) for m, r in zip(m4, refs)))
        row[f"dice_fp_pp_vs_{label}"] = fmean(fp)
        row[f"dice_fn_pp_vs_{label}"] = fmean(fn)
        row[f"dice_pct_m4_tp_{label}_fp"] = fmean(fixed_tp)
    return row


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("m3", type=Path)
    parser.add_argument("m4", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = [patient(args.m3, args.m4, f"V{i:02}") for i in range(1, 17)]
    with (args.m4 / "report/Final/validation/paired.csv").open(encoding="utf-8-sig") as src:
        units = {r["metric"]: r["delta_unit"] for r in csv.DictReader(src)
                 if r["scope"] == "all" and r["method"] == "M4-final" and r["control"] == "M2-B"}
    groups = [group("all", cases)]
    for label, gained in (("extra", True), ("no_extra", False)):
        subset = [c for c in cases if bool(c["M4-final"]["b_branches_gained_ids"]) == gained]
        groups.append(group(label, subset))
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "paired_m3.csv", list(paired(cases, units)))
    write(args.output / "branch_groups.csv", groups)
