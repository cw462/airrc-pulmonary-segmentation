"""PARSE2022 M4 native-mask scores and patient-paired comparisons."""
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


V, B = "V90k", "M2-B"
MAIN = ("dice", "cldice", "nsd", "tsens", "bdr80", "hd95")
EXTRA = ("tprec", "hd_pred_gt", "hd_gt_pred", "fp_ml", "fn_ml")
LOWER = {"hd95", "hd_pred_gt", "hd_gt_pred", "fp_ml", "fn_ml"}
COUNTS = ("gained", "lost", "fix_fn", "new_fp", "fix_fp", "new_fn",
          "b_gained", "b_gained_kept", "b_gained_lost", "b_branches_lost",
          "b_branches_gained", "skel_lost", "skel_gained",
          "fp_removed", "tp_removed", "tp_added", "fp_added")


def evaluate(i, b, masks):
    """Score V90k, the matching M2-B prediction and full-size M4 predictions."""
    from k4_io import image, paths, name
    from k4_score import score, skeleton_coordinates, extract_reference_branches, branch_coverages
    from k4_select import fold_indices

    if V in masks or B in masks:
        raise ValueError("V90k and M2-B are reserved controls")
    src = paths(i)
    v, geo = image(src["v"])
    sp = np.asarray(geo[1][::-1], float)
    pred = {V: v, B: np.asarray(b, bool)}
    pred.update({m: np.asarray(mask, bool) for m, mask in masks.items()})

    # Use one sparse index set for both shrinking and expanding the vessel wall.
    changed = np.zeros_like(v, order="C")
    for mask in (pred[m] for m in pred if m != V):
        if mask.shape != v.shape:
            raise ValueError("All methods must use the same native image grid")
        changed |= mask != v
    idx = np.flatnonzero(changed)
    del changed
    at = {m: mask.flat[idx] for m, mask in pred.items()}
    edits = {m: a ^ at[V] for m, a in at.items() if m != V}
    c = dict(idx=idx, group=np.arange(len(idx)), add=~at[V])
    y, _ = image(src["gt"], geo)
    rows = score(y, v, sp, geo[3], c, edits, full=True)

    # Branch identities are local to each patient. Equal BDR80 can hide a swap.
    graph = extract_reference_branches(skeleton_coordinates(y), sp[::-1], geo[3])
    coords = tuple(graph["coords_zyx"].T)
    branches = {}
    for m, mask in pred.items():
        _, details = branch_coverages(graph, mask)
        branches[m] = {r["branch_id"] for r in details if r["detected80"]}
    restored = branches[B] - branches[V]
    line_b = pred[B][coords]
    gt = y.flat[idx]
    fold = 0 if i >= 64 else next(j for j, ids in enumerate(fold_indices(), 1) if i in ids)
    for row in rows:
        m = row["method"]
        kept = restored & branches[m]
        gone = restored - branches[m]
        down = branches[B] - branches[m]
        up = branches[m] - branches[B]
        line = pred[m][coords]
        remove = at[B] & ~at[m]
        add = at[m] & ~at[B]
        row.update(case=name(i), fold=fold, b_gained=len(restored),
                   b_gained_kept=len(kept), b_gained_lost=len(gone),
                   b_gained_kept_ids=sorted(kept), b_gained_lost_ids=sorted(gone),
                   b_branches_lost=len(down), b_branches_gained=len(up),
                   b_branches_lost_ids=sorted(down), b_branches_gained_ids=sorted(up),
                   skel_lost=int((line_b & ~line).sum()), skel_gained=int((line & ~line_b).sum()),
                   fp_removed=int((remove & ~gt).sum()), tp_removed=int((remove & gt).sum()),
                   tp_added=int((add & gt).sum()), fp_added=int((add & ~gt).sum()))
    return rows


def _mean(x):
    return math.fsum(x) / len(x)


def _aggregate(data, cases, fold):
    n = len(cases)
    scope = dict(scope="fold" if fold else "all", fold=fold, n=n)
    values = {m: {k: np.asarray([group[c][k] for c in cases], float) for k in MAIN + EXTRA}
              for m, group in data.items()}
    draws = np.random.default_rng(2026).integers(n, size=(10000, n))
    summary, pairs = [], []
    for m, cols in values.items():
        row = dict(**scope, method=m)
        for k, x in cols.items():
            row[k], row[k + "_sd"] = _mean(x), float(x.std(ddof=1))
        for k in COUNTS:
            row[k] = sum(data[m][c][k] for c in cases)
        row["b_gained_kept_pct"] = (100. * row["b_gained_kept"] / row["b_gained"]
                                    if row["b_gained"] else None)
        row["b_gained_lost_cases"] = sum(data[m][c]["b_gained_lost"] > 0 for c in cases)
        wins = 0
        for control in (V, B):
            if m == V or m == control:
                continue
            for k, x in cols.items():
                ref = values[control][k]
                delta = x - ref
                sign = -1 if k in LOWER else 1
                if control == V and k in MAIN and sign * (row[k] - _mean(ref)) > 0:
                    wins += 1
                lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                unit = "mm" if k.startswith("hd") else "mL" if k.endswith("_ml") else "pp"
                pairs.append(dict(**scope, method=m, control=control, metric=k, delta_unit=unit,
                                  mean=row[k], control_mean=_mean(ref), delta=_mean(delta),
                                  delta_sd=float(delta.std(ddof=1)), lo95=float(lo), hi95=float(hi),
                                  improved=int((sign * delta > 0).sum()), tied=int((delta == 0).sum()),
                                  declined=int((sign * delta < 0).sum())))
        kept = all(row[k] >= _mean(values[B][k]) for k in ("tsens", "bdr80"))
        strict = wins == 6 and row["dice"] > 88.
        retained = row["b_gained_lost"] == 0
        row.update(wins=wins if m != V else None, six_pass=int(wins == 6) if m != V else None,
                   strict_pass=int(strict) if m != V else None, branch_pass=int(kept) if m != V else None,
                   retention_pass=int(retained) if m != V else None,
                   target_pass=int(strict and kept) if m != V else None,
                   full_pass=int(strict and kept and retained) if m != V else None)
        summary.append(row)
    return summary, pairs


def _report(summary, pairs, training, fold):
    rows = [r for r in summary if r["scope"] == "all"]
    title = "开发验证（16 例）"
    if training:
        title = f"训练池第 {fold} 折留出（16 例）" if fold else "训练池四折汇总（64 例）"
    text = ["# PARSE2022 肺动脉分割 · M4 " + title, ""]
    if training:
        text += ["冻结的上游模型使用过这些训练病例。折外结果仅比较纠错器，"
                 "不能据此判断开发验证或独立测试是否达标。", ""]
    else:
        text += ["固定开发验证集，独立测试集留出。", ""]
    text += ["患者等权均值。前五项为 %，NSD 容差为 1 mm。HD95 为 mm，取双向表面距离 P95 的较大者。"
             "粗体表示未舍入均值严格优于 VesMamba 90k。", "",
             "严格目标要求同一方法 Dice > 88% 且六项均值均优于 VesMamba。"
             "分支保持要求 Tsens 和 BDR80 均值均不低于 M2-B。联合目标同时要求严格目标和分支保持。"
             "另按原参考分支逐条统计 M2-B 新增达标分支的保留情况。", "",
             "| 方法 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ | 领先 | 严格目标 | 分支保持 | 联合目标 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]

    def table(cells):
        text.append("| " + " | ".join(map(str, cells)) + " |")

    for r in rows:
        cells = [r["method"]]
        for k in MAIN:
            better = (r[k] - rows[0][k]) * (-1 if k in LOWER else 1) > 0
            cells.append(f"**{r[k]:.5f}**" if better else f"{r[k]:.5f}")
        cells += (["—"] * 4 if r["method"] == V else [f"{r['wins']}/6"] +
                  ["是" if r[k] else "否" for k in ("strict_pass", "branch_pass", "target_pass")])
        table(cells)
    text += ["", "## 患者配对变化", "",
             "方法减去参照。前五项为百分点，HD95 为 mm，负的 ΔHD95 表示改善。", "",
             "| 方法 | 参照 | ΔDice | ΔclDice | ΔNSD | ΔTsens | ΔBDR80 | ΔHD95 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    d = {(p["method"], p["control"], p["metric"]): p["delta"] for p in pairs if p["scope"] == "all"}
    for r in rows[1:]:
        m = r["method"]
        for control in (V, B):
            if m != control:
                table([m, control] + [f"{d[m, control, k]:+.5f}" for k in MAIN])
    text += ["", "## 分支变化与双向纠错", "",
             "按患者和分支编号配对。保留数的分母是 M2-B 相对 VesMamba 新达到 80% 覆盖的分支数。"
             "新达标与跌落按 M2-B 的全部有效参考分支计算。骨架与体素数均为相对 M2-B 的全组变化计数。", "",
             "| 方法 | 新增分支保留 | 新达标 | 跌落 | 骨架新增 | 骨架丢失 | 撤回 FP | 误删 TP | 补回 TP | 误补 FP |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows[1:]:
        table([r["method"], f"{r['b_gained_kept']}/{r['b_gained']}"] +
              [r[k] for k in ("b_branches_gained", "b_branches_lost", "skel_gained", "skel_lost",
                              "fp_removed", "tp_removed", "tp_added", "fp_added")])
    if any(r["scope"] == "fold" for r in summary):
        text += ["", "## 各折结果", "",
                 "| 折 | 方法 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ |",
                 "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in summary:
            if r["scope"] == "fold":
                table([r["fold"], r["method"]] + [f"{r[k]:.5f}" for k in MAIN])
    text += ["", "[汇总表](summary.csv) 含样本标准差、骨架精确率、双向表面 P95、误检和漏分割体积。"
             "full_pass 额外要求所有 M2-B 新达标分支均保留。[配对表](paired.csv) "
             "按患者重采样 10,000 次给出配对均差的 95% 百分位区间，种子为 2026。"]
    return "\n".join(text)


def _publish(path, content):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as f:
        if isinstance(content, str):
            f.write(content + "\n")
        else:
            w = csv.DictWriter(f, list(content[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(content)
    Path(f.name).replace(path)


def summarize(rows, folder):
    """Summarize a complete patient-matched development cohort or held-out folds."""
    from k4_select import fold_indices

    data = {V: {}, B: {}}
    for row in rows:
        case = row["case"]
        group = data.setdefault(row["method"], {})
        if case in group:
            raise ValueError("Repeated method and case")
        group[case] = row
    cases = sorted(data[V])
    if any(group.keys() != data[V].keys() for group in data.values()):
        raise ValueError("Each method must score the same cases")
    folds = [[f"T{i+1:02d}" for i in sorted(ids)] for ids in fold_indices()]
    groups = [("", cases)]
    training = cases != [f"V{i:02d}" for i in range(1, 17)]
    single = None
    if training:
        if cases == [f"T{i:02d}" for i in range(1, 65)]:
            groups.extend((str(j), ids) for j, ids in enumerate(folds, 1))
        elif cases in folds:
            single = folds.index(cases) + 1
        else:
            raise ValueError("Expected a complete held-out fold, all 64 training cases or 16 validation cases")
    summary, pairs = [], []
    for fold, ids in groups:
        s, p = _aggregate(data, ids, fold)
        summary.extend(s)
        pairs.extend(p)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _publish(folder / "summary.csv", summary)
    _publish(folder / "paired.csv", pairs)
    _publish(folder / "REPORT.md", _report(summary, pairs, training, single))
    return summary, pairs
