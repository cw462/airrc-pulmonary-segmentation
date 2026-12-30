"""Paired validation of M3-A2 retractions and M3-B path additions."""
from pathlib import Path

import numpy as np

from m3_eval import V, B, MAIN, EXTRA, LOWER, _avg, _publish, pct


A, R = "M3-A2", "M3-B"
METHODS = (V, B, A, R)
COUNTS = ("gained", "lost", "fix_fn", "new_fp", "fix_fp", "new_fn",
          "b_gained", "b_gained_kept", "b_gained_lost", "b_branches_gained",
          "b_branches_lost", "skel_gained", "skel_lost", "fp_removed", "tp_removed",
          "path_tp", "path_fp", "path_skel", "path_branches", "path_recovered")


def score_paths(i, idx, take, removed, added):
    """Read one development case and score four predictions on the native grid."""
    from k4_io import image, paths
    from k4_score import score, skeleton_coordinates, extract_reference_branches, branch_coverages

    if not 64 <= i < 80:
        raise ValueError("Expected a PARSE2022 development case")
    idx = np.asarray(idx)
    take, removed, added = (np.asarray(x, bool) for x in (take, removed, added))
    if any(x.shape != idx.shape for x in (take, removed, added)):
        raise ValueError("M3 masks must match the full candidate vector")
    src = paths(i)
    v, geo = image(src["v"])
    base = v.ravel()[idx]
    if np.any(removed & ~(take & ~base)) or np.any(added & (base ^ take)):
        raise ValueError("Retractions must be B additions and paths must start on B negatives")
    # Reinstating a V voxel deleted by B cancels its original flip.
    edits = {B: take, A: take & ~removed, R: (take & ~removed) ^ added}
    y, _ = image(src["gt"], geo)
    sp = np.asarray(geo[1][::-1], float)
    candidates = dict(idx=idx, group=np.arange(len(idx)), add=~base)
    rows = score(y, v, sp, geo[3], candidates, edits, full=True)

    graph = extract_reference_branches(skeleton_coordinates(y), sp[::-1], geo[3])
    points = tuple(graph["coords_zyx"].T)
    branches, covered = {}, {}
    pred = v.copy(order="C")
    for method in METHODS:
        if method != V:
            pred.ravel()[idx] = base ^ edits[method]
        _, detail = branch_coverages(graph, pred)
        branches[method] = {r["branch_id"] for r in detail if not r["exclusion_reason"] and r["detected80"]}
        covered[method] = pred[points]

    gained = branches[B] - branches[V]
    truth = y.ravel()[idx]
    for row in rows:
        m = row["method"]
        detected = branches[m]
        kept, lost = gained & detected, gained - detected
        if row["gained"] != len(detected - branches[V]) or row["lost"] != len(branches[V] - detected):
            raise ValueError("Branch IDs disagree with the full-volume score")
        row.update(b_gained=len(gained), b_gained_kept=len(kept), b_gained_lost=len(lost),
                   b_gained_kept_ids=sorted(kept), b_gained_lost_ids=sorted(lost),
                   b_branches_gained=len(detected - branches[B]),
                   b_branches_lost=len(branches[B] - detected),
                   skel_gained=int((covered[m] & ~covered[B]).sum()),
                   skel_lost=int((covered[B] & ~covered[m]).sum()),
                   fp_removed=int((removed & ~truth).sum()) if m in (A, R) else 0,
                   tp_removed=int((removed & truth).sum()) if m in (A, R) else 0,
                   path_tp=int((added & truth).sum()) if m == R else 0,
                   path_fp=int((added & ~truth).sum()) if m == R else 0,
                   path_skel=int((covered[R] & ~covered[A]).sum()) if m == R else 0,
                   path_branches=len(detected - branches[A]) if m == R else 0,
                   path_recovered=len((detected - branches[A]) & gained) if m == R else 0)
    return rows


def _results(data, cases):
    n = len(cases)
    draws = np.random.default_rng(2026).integers(n, size=(10000, n))
    summary, pairs = [], []
    values = {m: {k: np.array([data[m][i][k] for i in cases], float) for k in MAIN + EXTRA}
              for m in METHODS}
    for j, m in enumerate(METHODS):
        row = dict(method=m, n=n)
        for k, x in values[m].items():
            row[k], row[k + "_sd"] = _avg(x), float(x.std(ddof=1))
        for k in COUNTS:
            row[k] = sum(data[m][i][k] for i in cases)
        row["b_gained_kept_pct"] = pct(row["b_gained_kept"], row["b_gained"])
        row["path_precision_pct"] = pct(row["path_tp"], row["path_tp"] + row["path_fp"])
        wins = 0
        for control in METHODS[:j]:
            for k, x in values[m].items():
                ref = values[control][k]
                d = x - ref
                sign = -1 if k in LOWER else 1
                if control == V and k in MAIN and sign * (row[k] - _avg(ref)) > 0:
                    wins += 1
                lo, hi = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
                unit = "mm" if k.startswith("hd") else "mL" if k.endswith("_ml") else "pp"
                pairs.append(dict(method=m, control=control, n=n, metric=k, delta_unit=unit,
                                  mean=row[k], control_mean=_avg(ref), delta=_avg(d),
                                  delta_sd=float(d.std(ddof=1)), lo95=float(lo), hi95=float(hi),
                                  improved=int((sign*d > 0).sum()), tied=int((d == 0).sum()),
                                  declined=int((sign*d < 0).sum())))
        kept = all(row[k] >= _avg(values[B][k]) for k in ("tsens", "bdr80"))
        strict = wins == 6 and row["dice"] > 88.
        row.update(wins=wins if m != V else None, six_pass=int(wins == 6) if m != V else None,
                   strict_pass=int(strict) if m != V else None, branch_pass=int(kept) if m != V else None,
                   target_pass=int(strict and kept) if m != V else None)
        summary.append(row)
    return summary, pairs


def _markdown(summary, pairs):
    last = summary[-1]
    state = "达到" if last["target_pass"] else "未达到"
    lines = ["# PARSE2022 肺动脉分割 · 路径补回开发验证", "",
             f"M3-B 的 Dice 为 **{last['dice']:.4f}%**，有 {last['wins']} 项均值严格优于 VesMamba，"
             f"{state}联合目标。M2-B 相对 VesMamba 新达标的 {last['b_gained']} 条分支中，"
             f"M3-B 保留 {last['b_gained_kept']} 条，丢失 {last['b_gained_lost']} 条。", "",
             "同一批 16 例患者等权平均。前五项为 %，NSD 容差 1 mm，HD95 为 mm。"
             "粗体表示优于 VesMamba 90k。严格目标要求 Dice > 88% 且六项均值严格优于 VesMamba。"
             "分支保持要求 Tsens 和 BDR80 均值均不低于 M2-B。联合目标要求同一份预测同时满足两项，按未舍入均值判定。", "",
             "| 方法 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ | 领先 | 严格目标 | 分支保持 | 联合达标 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]

    def table(cells):
        lines.append("| " + " | ".join(map(str, cells)) + " |")

    for r in summary:
        cells = [r["method"]]
        for k in MAIN:
            better = (r[k] - summary[0][k]) * (-1 if k in LOWER else 1) > 0
            cells.append(f"**{r[k]:.4f}**" if better else f"{r[k]:.4f}")
        cells += (["—"] * 4 if r["method"] == V else
                  [f"{r['wins']}/6"] + ["是" if r[k] else "否" for k in ("strict_pass", "branch_pass", "target_pass")])
        table(cells)
    lines += ["", "## 配对变化", "", "方法减参照。前五项为百分点，HD95 为 mm，负值表示距离缩短。", "",
              "| 方法 | 参照 | ΔDice | ΔclDice | ΔNSD | ΔTsens | ΔBDR80 | ΔHD95 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    delta = {(p["method"], p["control"], p["metric"]): p["delta"] for p in pairs}
    for j, m in enumerate(METHODS):
        for control in METHODS[:j]:
            table([m, control] + [f"{delta[m, control, k]:+.5f}" for k in MAIN])
    lines += ["", "## 参考分支与骨架", "",
              "按病例和参考分支编号追踪覆盖达到 80% 的分支。前两列只统计 M2-B 相对 VesMamba 新达标的分支，"
              "其余列统计相对 M2-B 的全部参考分支和骨架点变化。各列为 16 例合计。", "",
              "| 方法 | 保留 | 丢失 | 新达标 | 跌落 | 新命中骨架点 | 丢失骨架点 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary[1:]:
        table([r[k] for k in ("method", "b_gained_kept", "b_gained_lost", "b_branches_gained",
                              "b_branches_lost", "skel_gained", "skel_lost")])
    lines += ["", "## 补回代价", "",
              f"M3-A2 撤回了 {last['fp_removed']} 个误添体素，误删 {last['tp_removed']} 个真阳性体素。"
              f"M3-B 在此基础上补回 {last['path_tp']} 个真阳性体素，新增 {last['path_fp']} 个假阳性体素。"
              f"相对 M3-A2 多命中 {last['path_skel']} 个参考骨架点，新增 {last['path_branches']} 条达标分支，"
              f"其中 {last['path_recovered']} 条恢复了 M2-B 相对 VesMamba 新达标而 M3-A2 丢失的分支。", "",
              "[汇总表](summary.csv) 含样本标准差、骨架精确率、双向表面距离 P95 及误检和漏检体积。"
              "[配对表](paired.csv) 使用患者有放回重采样 10,000 次的 95% 百分位区间，种子 2026。"]
    return "\n".join(lines)


def report(rows, folder):
    """Summarize 16 matched development cases, keeping branch IDs local to each case."""
    groups = {m: {} for m in METHODS}
    for row in rows:
        group, case = groups[row["method"]], row["case"]
        if case in group:
            raise ValueError("Duplicate validation case")
        group[case] = row
    cases = sorted(groups[V])
    if len(cases) != 16 or any(d.keys() != groups[V].keys() for d in groups.values()):
        raise ValueError("Expected all four predictions on the same 16 validation cases")
    summary, pairs = _results(groups, cases)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _publish(folder / "summary.csv", summary)
    _publish(folder / "paired.csv", pairs)
    _publish(folder / "REPORT.md", _markdown(summary, pairs))
    return summary, pairs
