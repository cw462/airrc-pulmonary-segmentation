"""Aggregate complete PARSE2022 validation cohorts, paired by patient with V90k."""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


MAIN = ("dice", "cldice", "nsd", "tsens", "bdr80", "hd95")
EXTRA = ("tprec", "hd_pred_gt", "hd_gt_pred", "fp_ml", "fn_ml")
TOTALS = ("gained", "lost", "fix_fn", "new_fp", "fix_fp", "new_fn")
LOWER = {"hd95", "hd_pred_gt", "hd_gt_pred", "fp_ml", "fn_ml"}
STEPS = {f"M2-B_{k:05d}": k for k in range(2000, 10001, 2000)}
METHODS = ("V90k", "H1", "K4-C", "M1", "M2-A", *STEPS)
N = 16


def cohort(root, method):
    files = [root / method / f"V{i:02d}.json" for i in range(1, N + 1)]
    if not all(p.is_file() for p in files):
        return {}
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if any(row["method"] != method for row in rows):
        raise ValueError(f"{method} 评分记录与方法目录不一致")
    keys = MAIN + tuple(k for k in EXTRA + TOTALS if all(k in r for r in rows))
    data = {k: np.asarray([r[k] for r in rows], dtype=float) for k in keys}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError(f"{method} 评分含非有限值")
    return data


def avg(x):
    return math.fsum(x) / N


def results(data):
    summaries, pairs = [], []
    base = data["V90k"]
    if not base:
        return summaries, pairs
    selected = None
    if all(data[m] for m in STEPS):
        selected = max(STEPS, key=lambda m: (avg(data[m]["dice"]), -STEPS[m]))
    draws = np.random.default_rng(2026).integers(N, size=(10000, N))
    for method, cols in data.items():
        if not cols:
            continue
        row = dict(method=method, n=N, step=STEPS.get(method, ""),
                   selected=int(method == selected) if method in STEPS and selected else "")
        wins = 0
        for k in MAIN + EXTRA:
            if k not in cols:
                continue
            x = cols[k]
            row[k], row[k + "_sd"] = avg(x), x.std(ddof=1)
            if method == "V90k" or k not in base:
                continue
            d = x - base[k]
            sign = -1 if k in LOWER else 1
            lo, hi = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
            if k in MAIN and sign * (row[k] - avg(base[k])) > 0:
                wins += 1
            pairs.append(dict(method=method, control="V90k", n=N, metric=k,
                              delta_unit="mL" if k.endswith("_ml") else "mm" if k.startswith("hd") else "pp",
                              mean=row[k], control_mean=avg(base[k]), delta=avg(d), delta_sd=d.std(ddof=1),
                              lo95=lo, hi95=hi, improved=int((sign*d > 0).sum()),
                              tied=int((d == 0).sum()), declined=int((sign*d < 0).sum())))
        if method != "V90k":
            row.update(wins=wins, target_pass=int(wins == 6 and row["dice"] > 88))
        row.update({k: int(cols[k].sum()) for k in TOTALS if k in cols})
        summaries.append(row)
    return summaries, pairs


def report(rows, pairs):
    done = {r["method"] for r in rows}
    labels = {"V90k": "VesMamba 90k"}
    labels.update({m: f"M2-B +{step:,}" for m, step in STEPS.items()})
    text = ["# PARSE2022 肺动脉分割 · M2 开发验证", ""]
    if not rows:
        return "\n".join(text + ["VesMamba 90k 尚未完成 16 例评分，暂不进行配对比较。"])
    selected = next((r for r in rows if r["selected"] == 1), None)
    if selected:
        outcome = "达到" if selected["target_pass"] else "未达到"
        text.append(f"**M2-B 入选 +{selected['step']:,} 步**，Dice 为 {selected['dice']:.4f}%，"
                    f"六项中有 {selected['wins']} 项优于基线，{outcome}联合目标。")
    else:
        text.append(f"阶段结果。M2-B 已完成 {len(done.intersection(STEPS))}/5 轮整例验证，待五轮齐全后选轮。")
    text += ["", "M2-A 使用固定规则，M2-B 训练融合头。M2-B 按未舍入的平均 Dice 取最高轮，同分取较早轮。"
             "联合目标要求同一轮 Dice 严格超过 88%，且六项均值均严格优于 VesMamba 90k。", "",
             "同一批 16 例的患者等权均值。前五项为 %，HD95 为 mm，NSD 容差为 1 mm。"
             "粗体表示优于基线。样本标准差和分支得失总数见 [汇总表](summary.csv)。", "",
             "| 方法 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ | 优于基线 | 达标 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        m = r["method"]
        cells = [labels.get(m, m)]
        for k in MAIN:
            better = (r[k] - rows[0][k]) * (-1 if k in LOWER else 1) > 0
            cells.append(f"**{r[k]:.4f}**" if better else f"{r[k]:.4f}")
        cells += ["—", "—"] if m == "V90k" else [f"{r['wins']}/6", "是" if r["target_pass"] else "否"]
        text.append("| " + " | ".join(cells) + " |")
    if pairs:
        text += ["", "## 相对 VesMamba 90k 的变化", "",
                 "各项用方法减基线，前五项为百分点，HD95 为 mm，负值表示距离缩短。", "",
                 "| 方法 | ΔDice | ΔclDice | ΔNSD | ΔTsens | ΔBDR80 | ΔHD95 |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        delta = {(r["method"], r["metric"]): r["delta"] for r in pairs}
        for m in METHODS[1:]:
            if m in done:
                text.append("| " + labels.get(m, m) + " | " +
                            " | ".join(f"{delta[m, k]:+.5f}" for k in MAIN) + " |")
        text += ["", "[配对表](paired.csv) 列出逐例胜平负和均差的 95% 百分位区间。区间按患者有放回重采样 10,000 次，种子为 2026。"
                 "区间未校正多轮选模。均值领先不能单独证明稳定优势。"]
    return "\n".join(text)


def publish(path, value, columns=()):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as tmp:
        if isinstance(value, str):
            tmp.write(value + "\n")
        else:
            writer = csv.DictWriter(tmp, columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(value)
    Path(tmp.name).replace(path)


def main(root):
    rows, pairs = results({m: cohort(root / "scores", m) for m in METHODS})
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    fields = [x for k in MAIN + EXTRA for x in (k, k + "_sd")]
    publish(out / "summary.csv", rows, ["method", "n", "step", "selected", "wins", "target_pass", *fields, *TOTALS])
    publish(out / "paired.csv", pairs, ["method", "control", "n", "metric", "delta_unit", "mean", "control_mean",
            "delta", "delta_sd", "lo95", "hi95", "improved", "tied", "declined"])
    publish(out / "REPORT.md", report(rows, pairs))
    print("M2 complete cohorts", len(rows), "of", len(METHODS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
