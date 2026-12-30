"""Native-grid evaluation of one-layer retractions from M2-B."""
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.ndimage import label


V, B = "V90k", "M2-B"
MAIN = ("dice", "cldice", "nsd", "tsens", "bdr80", "hd95")
EXTRA = ("tprec", "hd_pred_gt", "hd_gt_pred", "fp_ml", "fn_ml")
LOWER = {"hd95", "hd_pred_gt", "hd_gt_pred", "fp_ml", "fn_ml"}
COUNTS = ("gained", "lost", "fix_fn", "new_fp", "fix_fp", "new_fn",
          "candidate_fp", "candidate_tp", "proposed", "retracted", "blocked",
          "fp_removed", "tp_removed", "b_gained", "b_gained_kept", "b_branches_lost",
          "b_skel_hits", "candidate_skel", "skel_lost")
RATES = ("fp_removed_pct", "tp_removed_pct", "b_gained_kept_pct", "skel_lost_pct")
NEIGHBOURS = np.ones((3, 3, 3), bool)


def guarded(b, flat, proposed):
    """Return accepted removals aligned to flat, visiting native C indices in order."""
    order = np.flatnonzero(proposed)
    order = order[np.argsort(flat[order])]
    accepted = np.zeros(len(flat), bool)
    padded = np.pad(b, 1)
    for j, (z, y, x) in zip(order, zip(*np.unravel_index(flat[order], b.shape))):
        patch = padded[z:z+3, y:y+3, x:x+3]
        patch[1, 1, 1] = False
        if label(patch, NEIGHBOURS)[1] == 1:
            accepted[j] = True
        else:
            patch[1, 1, 1] = True
    return accepted


def pct(n, d):
    return 100. * n / d if d else None


def evaluate(i, idx, take, loc, masks):
    """One patient. Only the V mask and proposals enter the connectivity decision."""
    from k4_io import image, paths
    from k4_score import score, skeleton_coordinates

    src = paths(i)
    v, geo = image(src["v"])
    idx, take, loc = np.asarray(idx), np.asarray(take, bool), np.asarray(loc, np.intp)
    base = v.ravel()[idx]
    if take.shape != idx.shape or not np.all(take[loc] & ~base[loc]):
        raise ValueError("M3 retractions must be additions by M2-B")
    flat = idx[loc]
    b = v.copy(order="C")
    b.ravel()[idx[take]] ^= True
    policies = {B: take}
    for method, mask in masks.items():
        proposed = np.asarray(mask, bool)
        if method in (B, V) or proposed.shape != loc.shape:
            raise ValueError("Expected one retraction proposal per M3 candidate")
        edited = take.copy()
        edited[loc[guarded(b, flat, proposed)]] = False
        policies[method] = edited

    y, _ = image(src["gt"], geo)
    line = np.ravel_multi_index(skeleton_coordinates(y).T, y.shape)
    hits = int(b.ravel()[line].sum())
    del b
    on_line = np.isin(flat, line)
    positive = y.ravel()[flat]
    ntp, nfp = int(positive.sum()), int((~positive).sum())
    c = dict(idx=idx, group=np.arange(len(idx)), add=~base)
    rows = score(y, v, np.asarray(geo[1][::-1]), geo[3], c, policies, full=True)
    anchor = next(r for r in rows if r["method"] == B)
    for row in rows:
        method = row["method"]
        row.update(candidate_fp=nfp, candidate_tp=ntp, b_gained=anchor["gained"],
                   b_skel_hits=hits, candidate_skel=int(on_line.sum()))
        if method == V:
            row.update(proposed=None, retracted=None, blocked=None, fp_removed=None, tp_removed=None,
                       b_gained_kept=None, b_branches_lost=None, skel_lost=None)
            row.update(dict.fromkeys(RATES))
            continue
        removed = ~policies[method][loc]
        proposed = 0 if method == B else int(np.count_nonzero(masks[method]))
        f, t = int((removed & ~positive).sum()), int((removed & positive).sum())
        lost = int((removed & on_line).sum())
        # M3 is a subset of B. No new reference branch can cross 80% upwards.
        kept = row["gained"]
        lost_branches = anchor["gained"] - kept + row["lost"] - anchor["lost"]
        row.update(proposed=proposed, retracted=f+t, blocked=proposed-f-t,
                   fp_removed=f, tp_removed=t, fp_removed_pct=pct(f, nfp), tp_removed_pct=pct(t, ntp),
                   b_gained_kept=kept, b_gained_kept_pct=pct(kept, anchor["gained"]),
                   b_branches_lost=lost_branches, skel_lost=lost, skel_lost_pct=pct(lost, hits))
    return rows


def _avg(values):
    return math.fsum(values) / len(values)


def _aggregate(data, cases, fold):
    n = len(cases)
    scope = dict(scope="all" if fold == "" else "fold", fold=fold, n=n)
    draws = np.random.default_rng(2026).integers(n, size=(10000, n))
    summaries, pairs = [], []
    values = {m: {k: np.array([group[i][k] for i in cases], float) for k in MAIN + EXTRA}
              for m, group in data.items()}
    for method, cols in values.items():
        s = dict(**scope, method=method)
        for k, x in cols.items():
            s[k], s[k + "_sd"] = _avg(x), float(x.std(ddof=1))
        for k in COUNTS + RATES:
            valid = [data[method][i][k] for i in cases if data[method][i][k] is not None]
            s[k] = (_avg(valid) if k in RATES else sum(valid)) if valid else None
            if k in RATES:
                s[k + "_n"] = len(valid)
        wins = 0
        for control in (V, B):
            if method == control or method == V:
                continue
            for k, x in cols.items():
                base = values[control][k]
                delta = x - base
                sign = -1 if k in LOWER else 1
                if k in MAIN and control == V and sign * (s[k] - _avg(base)) > 0:
                    wins += 1
                lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                unit = "mm" if k.startswith("hd") else "mL" if k.endswith("_ml") else "pp"
                pairs.append(dict(**scope, method=method, control=control, metric=k, delta_unit=unit,
                                  mean=s[k], control_mean=_avg(base), delta=_avg(delta),
                                  delta_sd=float(delta.std(ddof=1)), lo95=float(lo), hi95=float(hi),
                                  improved=int((sign*delta > 0).sum()), tied=int((delta == 0).sum()),
                                  declined=int((sign*delta < 0).sum())))
        kept = all(s[k] >= _avg(values[B][k]) for k in ("tsens", "bdr80"))
        s.update(wins=wins if method != V else None, six_pass=int(wins == 6) if method != V else None,
                 branch_pass=int(kept) if method != V else None,
                 target_pass=int(wins == 6 and s["dice"] > 88 and kept) if method != V else None)
        summaries.append(s)
    return summaries, pairs


def _report(summary, pairs):
    rows = [r for r in summary if r["scope"] == "all"]
    train = rows[0]["n"] == 64
    title = "训练池内四折评估（64 例）" if train else "开发验证（16 例）"
    scope = ("每折 16 例。VesMamba、H1、M1 已用过训练池病例，四折衡量纠错阶段的表现。"
             if train else "按预定方案报告开发验证结果。门限与模型选择限于训练池，独立测试集留出。")
    text = ["# PARSE2022 肺动脉分割 · M3 " + title, "", scope, "",
            "按患者等权平均。前五项为 %，NSD 容差 1 mm，HD95 为 mm。"
            "粗体表示优于 VesMamba 90k。联合达标要求同一方法 Dice > 88%，六项严格优于 VesMamba，"
            "且 Tsens 和 BDR80 均不低于 M2-B。比较使用未舍入均值。", "",
            "| 方法 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ | 领先 | 保持分支 | 联合达标 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    def table(cells):
        text.append("| " + " | ".join(map(str, cells)) + " |")

    def rate(x):
        return "—" if x is None else f"{x:.2f}%"

    for r in rows:
        cells = [r["method"]]
        for k in MAIN:
            better = (r[k] - rows[0][k]) * (-1 if k in LOWER else 1) > 0
            cells.append(f"**{r[k]:.4f}**" if better else f"{r[k]:.4f}")
        cells += ["—"] * 3 if r["method"] == V else [
            f"{r['wins']}/6", "是" if r["branch_pass"] else "否", "是" if r["target_pass"] else "否"]
        table(cells)
    text += ["", "## 配对变化", "", "方法减参照。前五项为百分点，HD95 为 mm，负值表示距离缩短。", "",
             "| 方法 | 参照 | ΔDice | ΔclDice | ΔNSD | ΔTsens | ΔBDR80 | ΔHD95 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    deltas = {(r["method"], r["control"], r["metric"]): r["delta"] for r in pairs if r["scope"] == "all"}
    for r in rows[1:]:
        for control in (V, B):
            m = r["method"]
            if m != control:
                table([m, control] + [f"{deltas[m, control, k]:+.5f}" for k in MAIN])
    text += ["", "## 撤回与分支保留", "",
             "按原图索引顺序逐点撤回，要求局部剩余前景恰有一个 26 连通分量。"
             "FP 撤回率、TP 误删率分别以候选中的误添、正确补入为分母。"
             "骨架损失率以 M2-B 覆盖的参考骨架点为分母。各率取分母非零病例的等权均值。", "",
             "| 方法 | FP 撤回 | 撤回率 | TP 误删 | 误删率 | 骨架丢失点 | 损失率 | B 新达标分支保留数 | 相对 B 跌落数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows[1:]:
        table([r["method"], r["fp_removed"], rate(r["fp_removed_pct"]), r["tp_removed"],
               rate(r["tp_removed_pct"]), r["skel_lost"], rate(r["skel_lost_pct"]),
               f"{r['b_gained_kept']}/{r['b_gained']}", r["b_branches_lost"]])
    text += ["", "计数为全组总数。新达标分支指相对 VesMamba 从覆盖不足 80% 升至至少 80% 的参考分支。"
             "相对 B 跌落数包括 B 已达标的全部分支中撤回后覆盖不足 80% 的分支。", "",
             "[汇总表](summary.csv) 含样本标准差、骨架精确率、双向表面距离 P95、FP 和 FN 体积。"
             "[配对表](paired.csv) 按患者重采样 10,000 次计算均差的 95% 百分位区间，种子 2026。"]
    if train:
        text += ["", "## 各折结果", "", "| 折 | 方法 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ |",
                 "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in summary:
            if r["scope"] == "fold":
                table([r["fold"], r["method"]] + [f"{r[k]:.4f}" for k in MAIN])
    return "\n".join(text)


def _publish(file, content):
    with NamedTemporaryFile("w", dir=file.parent, encoding="utf-8", newline="", delete=False) as tmp:
        if isinstance(content, str):
            tmp.write(content + "\n")
        else:
            writer = csv.DictWriter(tmp, list(content[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(content)
    Path(tmp.name).replace(file)


def summarize(rows, folder):
    """Publish a complete 64-patient four-fold run or a 16-patient development run."""
    folder = Path(folder)
    data = {V: {}, B: {}}
    folds = {}
    for row in rows:
        case, fold = row["case"], row["fold"]
        group = data.setdefault(row["method"], {})
        if case in group or folds.setdefault(case, fold) != fold:
            raise ValueError("Duplicate patient or inconsistent fold")
        group[case] = row
    cases = sorted(folds)
    if len(cases) not in (16, 64) or any(group.keys() != folds.keys() for group in data.values()):
        raise ValueError("Expected all methods on the same 64 or 16 patients")
    groups = [("", cases)]
    if len(cases) == 64:
        groups += [(f, [i for i in cases if folds[i] == f]) for f in sorted(set(folds.values()))]
        if len(groups) != 5 or any(len(ids) != 16 for _, ids in groups[1:]):
            raise ValueError("Expected four 16-patient folds")
    elif len(set(folds.values())) > 1 or any(str(i).startswith("T") for i in cases):
        raise ValueError("A partial training run cannot be reported as development validation")
    summary, pairs = [], []
    for fold, ids in groups:
        s, p = _aggregate(data, ids, fold)
        summary.extend(s)
        pairs.extend(p)
    folder.mkdir(parents=True, exist_ok=True)
    _publish(folder / "summary.csv", summary)
    _publish(folder / "paired.csv", pairs)
    _publish(folder / "REPORT.md", _report(summary, pairs))
    return summary, pairs
