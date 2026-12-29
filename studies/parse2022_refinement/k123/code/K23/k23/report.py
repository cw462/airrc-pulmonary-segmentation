"""Patient-paired K2/K3 evaluation on val16. No model, images or test data required.

Run: python -m k23.report RUN_ROOT [--demo]
A val_00000.csv is the same-device replay of V90k, not a candidate.
"""
import json
import argparse
import csv
import math
import os
from pathlib import Path
import tempfile

import numpy as np


IDS = tuple(f"V{i:02d}" for i in range(1, 17))
STEPS = (2000, 4000, 6000, 8000, 10000)
CORE = ("dice", "bdr80", "hd95")
UP = ("dice", "bdr80", "cldice", "nsd", "tsens", "tprec")
METRICS = CORE + UP[2:] + ("fp_ml", "fn_ml", "longest_gap_mm", "missed_length_mm", "gaps_ge3mm")
NAMES = dict(zip(METRICS, ("Dice", "BDR80", "HD95", "clDice", "NSD", "Tsens", "Tprec",
                           "FP", "FN", "最长缺口", "漏检总长度", "≥3 mm 缺口数")))
UNITS = {k: ("pp" if k in UP else "mL" if k.endswith("_ml") else
             "count" if k == "gaps_ge3mm" else "mm") for k in METRICS}
PAIR_KEYS = ("arm", "step", "metric", "n", "direction", "delta_unit", "mean", "v_mean", "delta",
             "lo95", "hi95", "improved", "tied", "declined", "worst_case", "worst_delta",
             "min_loo_delta", "max_loo_delta")
CASE_KEYS = ("arm", "step", "case", "metric", "value", "v_value", "delta", "delta_unit",
             "loo_delta_without_case")
GROUP_KEYS = ("arm", "step", "reference", "stratum", "n", "dice_wins", "fp_increased",
              "fn_increased", "delta_dice", "delta_bdr80", "delta_hd95", "delta_fp_ml", "delta_fn_ml")


def _read(path, demo):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        need = {"case", *(CORE if demo else METRICS)}
        if len(set(cols)) != len(cols) or not need.issubset(cols):
            raise ValueError(f"{path.name} has duplicate columns or lacks {sorted(need-set(cols))}")
        rows = {}
        for row in reader:
            code = row["case"]
            if code not in IDS or code in rows or None in row:
                raise ValueError(f"{path.name} contains an unknown or duplicate case, or excess columns")
            rows[code] = row
    if len(rows) != len(IDS):
        raise ValueError(f"{path.name} requires all 16 cases V01..V16")
    values = {}
    for k in METRICS:
        if k not in cols:
            continue
        try:
            x = np.asarray([rows[i][k] for i in IDS], dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"{path.name} invalid numeric column {k}") from None
        if (not np.isfinite(x).all() or np.min(x) < 0 or (k in UP and np.max(x) > 100)
                or (k == "gaps_ge3mm" and np.any(x != np.floor(x)))):
            raise ValueError(f"{path.name} contains missing or out-of-range {k}")
        if k in ("dice", "bdr80") and 0 < np.max(x) <= 1:
            raise ValueError(f"{path.name} expects percentages 0..100 for {k}")
        values[k] = x
    return values


def _avg(x):
    return math.fsum(x) / len(x)


def _pairs(step, base, scored, draws, arm):
    pairs, cases = {}, []
    for k in base:
        v, x = base[k], scored[k]
        diff = x - v
        benefit = diff if k in UP else -diff
        lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
        loo = (math.fsum(diff) - diff) / (len(IDS)-1)
        worst = int(np.argmin(benefit))
        pairs[k] = dict(arm=arm, step=step, metric=k, n=len(IDS),
                        direction="higher" if k in UP else "lower", delta_unit=UNITS[k],
                        mean=_avg(x), v_mean=_avg(v), delta=_avg(diff), lo95=lo, hi95=hi,
                        improved=int((benefit>0).sum()), tied=int((benefit==0).sum()),
                        declined=int((benefit<0).sum()), worst_case=IDS[worst],
                        worst_delta=diff[worst], min_loo_delta=loo.min(), max_loo_delta=loo.max())
        for j, code in enumerate(IDS):
            cases.append(dict(arm=arm, step=step, case=code, metric=k, value=x[j], v_value=v[j],
                              delta=diff[j], delta_unit=UNITS[k], loo_delta_without_case=loo[j]))
    return pairs, cases


def _groups(step, v, x, arm):
    if not {"fp_ml","fn_ml"}.issubset(v):
        return []
    diff = {m:x[m]-v[m] for m in (*CORE, "fp_ml", "fn_ml")}
    sign = np.sign(v["fp_ml"]-v["fn_ml"])
    result = []
    for label, mask in [("ALL", np.ones_like(sign, dtype=bool)), ("FP>FN", sign>0),
                        ("FN>FP", sign<0), ("FP=FN", sign==0)]:
        if not mask.any():
            continue
        result.append(dict(arm=arm, step=step, reference="V90k", stratum=label, n=int(mask.sum()),
                           dice_wins=int((diff["dice"][mask]>0).sum()),
                           fp_increased=int((diff["fp_ml"][mask]>0).sum()),
                           fn_increased=int((diff["fn_ml"][mask]>0).sum()),
                           **{"delta_"+m:_avg(a[mask]) for m,a in diff.items()}))
    return result


def _select(raw, scores, steps, demo, arm):
    missing = [s for s in (0,*steps) if s not in raw]
    row = dict(arm=arm, demo=int(demo), status="incomplete", missing_steps=" ".join(map(str,missing)),
               selected_step="", fixed_final_step=steps[-1] if steps[-1] in scores else "",
               selected_dice="", delta_dice_pp="", delta_bdr80_pp="", delta_hd95_mm="",
               joint_point_pass="", target_pass="", marginal_intervals_direction_screen="", min_loo_dice_pp="")
    if missing:
        return row
    best = max(steps, key=lambda s:scores[s]["dice"]["mean"])
    d,b,h = [scores[best][k] for k in CORE]
    joint = d["delta"]>0 and b["delta"]>=0 and h["delta"]<=0
    target = joint and d["mean"]>88.
    robust = d["lo95"]>0 and b["lo95"]>=0 and h["hi95"]<=0
    row.update(status="demo" if demo else "target" if target else "progress" if joint else "stop",
               selected_step=best, selected_dice=d["mean"], delta_dice_pp=d["delta"],
               delta_bdr80_pp=b["delta"], delta_hd95_mm=h["delta"],
               joint_point_pass=int(joint), target_pass=int(target),
               marginal_intervals_direction_screen=int(robust), min_loo_dice_pp=d["min_loo_delta"])
    return row


def _markdown(demo, summary, scores, choice, groups):
    status = choice["status"]
    heading = "合成演练 · 禁止作为实验成绩" if demo else "PARSE2022 · {ARM} 单种子验证"
    decision = dict(incomplete="缺少预定轮次，暂不选模。缺少步数为 "+choice["missing_steps"]+"。",
                    demo="仅核对程序和统计流程。合成数值不进入研究结果。",
                    stop="停止本配置。选中轮未能同时提高 Dice、守住 BDR80 和 HD95。",
                    progress="三项均值方向达标，但 Dice 尚未严格超过 88%，仅记录为开发进展。",
                    target="选中轮达到开发目标。先与 Vmatch 对照并核查算力、患者一致性和种子稳定性。")
    lines = ["# "+heading, "", "**"+decision[status]+"**", "",
             "0 步为本机 VesMamba 90k 重测。各轮统计均按同一批 16 例等权。"
             "在全部预定轮次齐全后按未舍入的平均 Dice 取最大值，同分取早。"
             "若该轮未守住约束，不改选其他轮次。", "",
             "## 整例均值", "",
             "| 组别 | 步数 | Dice ↑ (%) | BDR80 ↑ (%) | HD95 ↓ (mm) | 角色 |",
             "|---|---:|---:|---:|---:|---|"]
    best, last = choice["selected_step"], choice["fixed_final_step"]
    for row in summary:
        step = row["step"]
        tags = [s for test,s in ((step==best,"选中轮"), (step==last,"固定终点"), (step==0,"基线")) if test]
        lines.append(f'| {row["arm"]} | {step} | {row["dice"]:.6f} | {row["bdr80"]:.6f} | '
                     f'{row["hd95"]:.6f} | {"、".join(tags) or "—"} |')
    if not summary:
        lines.append("| — | — | — | — | — | 等待首轮 |")
    if not demo:
        lines += ["", "开发目标要求 {ARM} 的 Dice 同时高于 V90k 和 88%，BDR80 不低于 V90k，HD95 不高于 V90k。"]
    for s in dict.fromkeys([best,last]):
        if not s:
            continue
        tag = "选中轮与固定终点" if s==best==last else "选中轮" if s==best else "固定终点"
        lines.extend(["", f"## {tag}（+{s} 步）", "",
                      "| 指标 | {ARM} − V90k [95% 区间] | 改善 / 持平 / 变差 | 最差病例及差值 | 去一例后的差值范围 |",
                      "|---|---:|---:|---:|---:|"])
        for k,r in scores[s].items():
            lines.append(f'| {NAMES[k]} ({UNITS[k]}) | {r["delta"]:+.5f} [{r["lo95"]:+.5f}, {r["hi95"]:+.5f}] | '
                         f'{r["improved"]} / {r["tied"]} / {r["declined"]} | {r["worst_case"]} {r["worst_delta"]:+.5f} | '
                         f'[{r["min_loo_delta"]:+.5f}, {r["max_loo_delta"]:+.5f}] |')
        if not demo:
            uncertain = [NAMES[k] for k in CORE if scores[s][k]["lo95"]<=0<=scores[s][k]["hi95"]]
            if uncertain:
                lines.extend(["", "、".join(uncertain)+" 的配对区间含零，相应优势尚未确立。"])
            d = scores[s]["dice"]
            if d["delta"]>0 and d["min_loo_delta"]<=0:
                lines.extend(["","至少去掉一例后平均 Dice 增益消失，需复核病例依赖。"])
        sub = [r for r in groups if r["step"]==s]
        if sub:
            lines.extend(["", "按基线误检与漏检体积分组，仅用于验证后解释。", "",
                          "| 组别 | Dice 提高 | ΔDice (pp) | ΔFP (mL) | ΔFN (mL) | FP 增加 | FN 增加 |",
                          "|---|---:|---:|---:|---:|---:|---:|"])
            for r in sub:
                lines.append(f'| {r["stratum"]} | {r["dice_wins"]}/{r["n"]} | {r["delta_dice"]:+.5f} | '
                             f'{r["delta_fp_ml"]:+.5f} | {r["delta_fn_ml"]:+.5f} | '
                             f'{r["fp_increased"]}/{r["n"]} | {r["fn_increased"]}/{r["n"]} |')
    lines.extend(["", "## 解读范围", "",
                  "差值保留原符号，pp 为百分点。HD95、误检和漏检体积、缺口和漏检长度越小越好。"
                  "按代号 V01–V16 配对，以种子 2026 按患者有放回重采样 10,000 次，取均值差的 2.5% 和 97.5% 分位数。"
                  "最差病例按改善方向判断，并列取较早代号。",
                  "", "同一批病例参与选模，区间未校正多轮比较或选择偏差。按真值误差分组可能受到回归均值影响。"
                  "单种子区间无法衡量训练种子的波动，不构成独立测试或公开基准领先的证据。"])
    return "\n".join(lines)+"\n"


def _write(path, rows, keys):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def generate(root:Path, demo:bool=False)->Path:
    """Only complete K2/K3 evaluation sets qualify for selection. Return the Markdown path."""
    root = Path(root)
    cfg=json.loads((root/'config.json').read_text(encoding='utf-8'))
    if cfg['demo']!=demo: raise ValueError('Mode differs from frozen run config')
    arm=cfg['arm']
    if arm not in ('K2','K3'):
        raise ValueError('A K2 or K3 run is required')
    if not root.is_dir():
        raise FileNotFoundError(root)
    steps = (1,2) if demo else STEPS
    raw = {}
    for s in (0,*steps):
        p = root / f"val_{s:05d}.csv"
        if p.exists():
            raw[s] = _read(p,demo)
    if raw and any(set(x)!=set(next(iter(raw.values()))) for x in raw.values()):
        raise ValueError("Validation files use different metric lists")
    metrics = list(next(iter(raw.values()))) if raw else list(METRICS)
    draws = np.random.default_rng(2026).integers(0,len(IDS),size=(10000,len(IDS)))
    scores, cases, summary, groups = {}, [], [], []
    for s,x in raw.items():
        summary.append(dict(arm=arm if s else "V90k", step=s, n=len(IDS), demo=int(demo),
                            **{m:_avg(v) for m,v in x.items()},
                            **{m+"_sd":float(np.std(v,ddof=1)) for m,v in x.items()}))
        if not s or 0 not in raw:
            continue
        scores[s], paired_cases = _pairs(s,raw[0],x,draws,arm)
        cases.extend(paired_cases)
        groups.extend(_groups(s,raw[0],x,arm))
    choice = _select(raw,scores,steps,demo,arm)
    md = _markdown(demo,summary,scores,choice,groups).replace("{ARM}",arm)
    edits, flips = [], []
    if not demo:
        edits, flips = _diagnostics(root, raw, steps)
        md += _details(arm, root, edits, flips)
    dest = root/"report"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest,prefix=".pending-") as tmp:
        tmp = Path(tmp)
        _write(tmp/"validation.csv",summary,["arm","step","n","demo",*metrics,*(m+"_sd" for m in metrics)])
        _write(tmp/"selection.csv",[choice],list(choice))
        _write(tmp/"paired.csv",[r for group in scores.values() for r in group.values()],PAIR_KEYS)
        _write(tmp/"case_deltas.csv",cases,CASE_KEYS)
        _write(tmp/"direction_groups.csv",groups,GROUP_KEYS)
        (tmp/"REPORT.md").write_text(md,encoding="utf-8")
        names = ["validation.csv","paired.csv","case_deltas.csv","direction_groups.csv","selection.csv","REPORT.md"]
        if edits:
            _write(tmp/"regions.csv",edits,list(edits[0]))
            _write(tmp/"branch_summary.csv",flips,list(flips[0]))
            names.extend(["regions.csv","branch_summary.csv"])
        for name in names:
            os.replace(tmp/name,dest/name)
    return dest/"REPORT.md"


def _diagnostics(root, raw, steps):
    """Check each patient's decompositions before pooling the counts."""
    edits, flips = [], []
    regions = ('within_1p6mm','beyond_1p6mm')
    events = ('fix_fn','new_fp','fix_fp','new_fn')
    changes = ('n','lost','gained','lost_from_80_to_90','lost_from_90_to_100')
    for step in steps:
        if step not in raw or 0 not in raw:
            continue
        def records(stem, expected):
            with (root/f'{stem}_{step:05d}.csv').open(encoding='utf-8-sig', newline='') as file:
                data = list(csv.DictReader(file))
            if (len(data)!=expected or {x['case'] for x in data}!=set(IDS)
                or any(int(x['step'])!=step for x in data)):
                raise ValueError(f'Incomplete or mismatched {stem} at step {step}')
            return data
        rec=records('edit_regions',32)
        local={case:0. for case in IDS}
        for region in regions:
            sub=[r for r in rec if r['region']==region]
            if len(sub)!=16 or {x['case'] for x in sub}!=set(IDS):
                raise ValueError('Incomplete region')
            for r in sub:
                if any(int(r[k])<0 for k in events):
                    raise ValueError('Negative event count')
                local[r['case']]+=float(r['dice_contribution_pp'])
            a,b,c,e=[sum(int(x[k]) for x in sub) for k in events]
            edits.append(dict(step=step,region=region,fix_fn=a,new_fp=b,fix_fp=c,new_fn=e,
                add_precision=a/(a+b) if a+b else '',delete_precision=c/(c+e) if c+e else '',
                delta_dice_pp=math.fsum(float(x['dice_contribution_pp']) for x in sub)/16))
        sub=records('branch_flips',16)
        branch={}
        for r in sub:
            n,lost,gained,low,high=[int(r[k]) for k in changes]
            if n<=0 or min(lost,gained,low,high)<0 or lost+gained>n or low+high!=lost:
                raise ValueError('Invalid branch counts')
            branch[r['case']]=100.*(gained-lost)/n
        for metric, contributions in (('dice',local),('bdr80',branch)):
            if not np.allclose([contributions[i] for i in IDS],
                               raw[step][metric]-raw[0][metric], atol=1.e-5, rtol=0):
                raise ValueError(f'Patient {metric} decomposition does not close')
        flips.append(dict(step=step,delta_bdr80_pp=_avg(branch.values()),
                          **{k:sum(int(x[k]) for x in sub) for k in changes}))
    return edits, flips


def _details(arm, root, edits, flips):
    lines = ["", "## 误删、误添与分支变化", "",
             "沿原始网格统计距异类真值体素不超过 1.6 mm 的边界带及带外区域。"
             "体素和分支数为全组总计，Dice 贡献与 BDR80 差按患者等权。"
             "新增检出和失检均依照同一真值分支是否达到 80% 覆盖计算。", "",
             "| 步数 | 边界带内 / 外 ΔDice (pp) | 修复漏检 / 新增误检体素 | 修复误检 / 新增漏检体素 | 新检出 / 失检分支 | 失检中原覆盖 ≥90% |",
             "|---:|---:|---:|---:|---:|---:|"]
    for r in flips:
        parts = [x for x in edits if x["step"]==r["step"]]
        a,b,c,e = [sum(x[k] for x in parts) for k in ("fix_fn","new_fp","fix_fp","new_fn")]
        lines.append(f'| {r["step"]} | {parts[0]["delta_dice_pp"]:+.5f} / {parts[1]["delta_dice_pp"]:+.5f} | '
                     f'{a} / {b} | {c} / {e} | {r["gained"]} / {r["lost"]} | {r["lost_from_90_to_100"]} |')
    lines += ["", "## 资源与对照", "", "相同的更新次数不能保证总耗时、显存或计算量相同。完成后另行与 Vmatch 配对。"]
    if arm=="K2":
        cap=root/'wall_ceiling.csv'
        if cap.exists():
            with cap.open(encoding='utf8',newline='') as f:
                records=list(csv.DictReader(f))
            if len(records)!=16 or [r['case'] for r in records]!=list(IDS):
                raise ValueError('Missing wall coverage diagnostics')
            upper=_avg([float(r['oracle_upper_dice']) for r in records])
            lines+=['',f'K2 可编辑区域的事后理想 Dice 上限为 {upper:.5f}%。'
                     '该值使用真实标签改正全部允许的错误，且忽略新增连通性和风险阈值，仅用于定位瓶颈。'
                     '它不能作为实测成绩或选轮依据。']
        source=root/"teacher_cost.json"
        t=json.loads(source.read_text(encoding="utf-8"))["seconds"] if source.exists() else None
        cost="未知，不能判断等时预算下的表现" if t is None else f"{float(t):.3f} 秒"
        lines += ["", f"K2 的 V90k 离线推理成本为{cost}。K2 训练使用原始网格稀疏采样，与 Vmatch 的裁块采样不同，整体差异不能单独归因于模型结构。"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--demo",action="store_true")
    args=parser.parse_args()
    print(generate(args.root,args.demo))
