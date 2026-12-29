"""Post-hoc Dice for removing false additions within or beyond the 1.6 mm label boundary."""
import csv
from pathlib import Path
from statistics import mean


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def remove_errors(measured, remove_all, count, total):
    """Interpolate inverse Dice. Removing false positives holds the numerator fixed."""
    if not 0 <= count <= total:
        raise ValueError("Inconsistent false addition counts")
    if not total:
        return measured
    fraction = count / total
    return 1 / ((1 - fraction) / measured + fraction / remove_all)


def audit(folder):
    for step in range(2000, 10001, 2000):
        edits = read(folder / f"experts_{step:05d}.csv")
        regions = read(folder / f"edit_regions_{step:05d}.csv")
        counts = {(r["case"], r["region"]): int(r["new_fp"]) for r in regions}
        if len(edits) != 16 or len({r["case"] for r in edits}) != 16 or len(counts) != 32:
            raise ValueError("Expected 16 patients with two regions each")
        cases = []
        for r in edits:
            inside = counts[r["case"], "within_1p6mm"]
            outside = counts[r["case"], "beyond_1p6mm"]
            total = int(r["wall_wrong"]) + int(r["extension_wrong"])
            if inside + outside != total:
                raise ValueError("Region and expert counts differ")
            d = float(r["measured"])
            all_fp = float(r["reject_false_adds_GT"])
            cases.append(dict(measured=d,
                              reject_outside_false_adds_GT=remove_errors(d, all_fp, outside, total),
                              reject_inside_false_adds_GT=remove_errors(d, all_fp, inside, total),
                              reject_false_adds_GT=all_fp,
                              restore_true_deletes_GT=float(r["restore_true_deletes_GT"]),
                              correct_only_GT=float(r["correct_only_GT"])))
        yield dict(step=step, n=len(cases), **{k: mean(s[k] for s in cases) for k in cases[0]})


if __name__ == "__main__":
    import sys

    rows = list(audit(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
