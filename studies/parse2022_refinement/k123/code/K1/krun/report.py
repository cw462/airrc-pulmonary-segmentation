"""Patient-paired K1 evaluation on val16. No model, images or test data required.

Run: python -m krun.report RUN_ROOT [--demo]
The V90k replay in val_00000.csv is excluded from checkpoint selection.
"""
import json
import argparse
import csv
import math
import os
from pathlib import Path
import tempfile

import numpy as np


ARM = "K1"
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


def _pairs(step, base, scored, draws, arm=ARM):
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


def _groups(step, v, x):
    if not {"fp_ml","fn_ml"}.issubset(v):
        return []
    diff = {m:x[m]-v[m] for m in (*CORE, "fp_ml", "fn_ml")}
    sign = np.sign(v["fp_ml"]-v["fn_ml"])
    result = []
    for label, mask in [("ALL", np.ones_like(sign, dtype=bool)), ("FP>FN", sign>0),
                        ("FN>FP", sign<0), ("FP=FN", sign==0)]:
        if not mask.any():
            continue
        result.append(dict(arm=ARM, step=step, reference="V90k", stratum=label, n=int(mask.sum()),
                           dice_wins=int((diff["dice"][mask]>0).sum()),
                           fp_increased=int((diff["fp_ml"][mask]>0).sum()),
                           fn_increased=int((diff["fn_ml"][mask]>0).sum()),
                           **{"delta_"+m:_avg(a[mask]) for m,a in diff.items()}))
    return result


def _select(raw, scores, steps, demo):
    missing = [s for s in (0,*steps) if s not in raw]
    row = dict(arm=ARM, demo=int(demo), status="incomplete", missing_steps=" ".join(map(str,missing)),
               selected_step="", fixed_final_step=steps[-1] if steps[-1] in scores else "",
               selected_dice="", delta_dice_pp="", delta_bdr80_pp="", delta_hd95_mm="",
               joint_point_pass="", target_pass="", simultaneous_direction_screen="", min_loo_dice_pp="")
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
               simultaneous_direction_screen=int(robust), min_loo_dice_pp=d["min_loo_delta"])
    return row


def _markdown(demo, summary, scores, choice, groups):
    status = choice["status"]
    heading = "合成演练 · 禁止作为实验成绩" if demo else "PARSE2022 · {ARM} 单种子验证"
    decision = dict(incomplete="缺少预定轮次，暂不选模。缺少步数为 "+choice["missing_steps"]+"。",
                    demo="仅核对程序和统计流程。合成数值不进入研究结果。",
                    stop="停止本配置。选中轮未能同时提高 Dice、守住 BDR80 和 HD95。",
                    progress="三项均值方向达标，但 Dice 尚未严格超过 88%，仅记录为开发进展。",
                    target="选中轮达到开发目标。先复核同卡结果，再锁定方法并开展独立确认。")
    lines = ["# "+heading, "", "**"+decision[status]+"**", "",
             "0 步为本机 VesMamba 90k 重测。各轮统计均按同一批 16 例等权。"
             "在全部预定轮次齐全后按未舍入的平均 Dice 取最大值，同分取早。"
             "若该轮未守住约束，不改选其他轮次。", "",
             "## 整例均值", "",
             "| 组别 | 步数 | Dice ↑ (%) | clDice ↑ (%) | NSD ↑ (%) | Tsens ↑ (%) | BDR80 ↑ (%) | HD95 ↓ (mm) | 角色 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    best, last = choice["selected_step"], choice["fixed_final_step"]
    for row in summary:
        step = row["step"]
        tags = [s for test,s in ((step==best,"选中轮"), (step==last,"固定终点"), (step==0,"基线")) if test]
        cols = ["dice", "cldice", "nsd", "tsens", "bdr80", "hd95"]
        values = " | ".join(f'{row[k]:.6f}' if k in row else "—" for k in cols)
        lines.append(f'| {row["arm"]} | {step} | {values} | {"、".join(tags) or "—"} |')
    if not summary:
        lines.append("| — | — | — | — | — | — | — | — | 等待首轮 |")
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


def _records(path,step,count):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if (len(rows)!=count or {x["case"] for x in rows}!=set(IDS)
            or any(int(x.get("step",step))!=step for x in rows)):
        raise ValueError(f"Incomplete or misidentified statistics in {path.name}")
    return rows


def _close(x,y,label):
    if not math.isclose(x,y,abs_tol=1.e-5,rel_tol=0):
        raise ValueError(f"Patient-level decomposition mismatch {label}")


def _diagnostics(root, raw, scores):
    """Match per-case edit counts to masks, BDR80 to reference branch events."""
    edits, flips, actions = [], [], []
    edit_keys = ("fix_fn","new_fp","fix_fp","new_fn")
    flip_keys = ("n","lost","gained","lost_from_80_to_90","lost_from_90_to_100")
    act_keys = ("n_add","n_drop","allow_add","allow_drop","added_vox","deleted_vox")
    for step in scores:
        rec=_records(root/f"edit_regions_{step:05d}.csv",step,32)
        if any(int(x[k])<0 for x in rec for k in edit_keys):
            raise ValueError("Negative regional count")
        for region in ("within_1p6mm","beyond_1p6mm"):
            sub=[x for x in rec if x["region"]==region]
            if len(sub)!=16 or len({x["case"] for x in sub})!=16:
                raise ValueError("Incomplete region")
            a,b,c,e=[sum(int(x[k]) for x in sub) for k in edit_keys]
            edits.append(dict(step=step,region=region,fix_fn=a,new_fp=b,fix_fp=c,new_fn=e,
                add_precision=a/(a+b) if a+b else "",delete_precision=c/(c+e) if c+e else "",
                delta_dice_pp=math.fsum(float(x["dice_contribution_pp"]) for x in sub)/16))
        events=_records(root/f"branch_flips_{step:05d}.csv",step,16)
        changes = {}
        for row in events:
            case=row["case"]
            i=IDS.index(case)
            n,lost,gain,low,high=[int(row[k]) for k in flip_keys]
            if n<=0 or min(lost,gain,low,high)<0 or low+high!=lost or lost+gain>n:
                raise ValueError("Invalid branch counts")
            _close(100.*(gain-lost)/n,raw[step]["bdr80"][i]-raw[0]["bdr80"][i],case+" BDR80")
            bands=[x for x in rec if x["case"]==case]
            _close(sum(float(x["dice_contribution_pp"]) for x in bands),
                   raw[step]["dice"][i]-raw[0]["dice"][i],case+" Dice")
            a,b,c,e=[sum(int(x[k]) for x in bands) for k in edit_keys]
            changes[case]=(a+b,c+e)
        flips.append(dict(step=step,delta_bdr80_pp=scores[step]["bdr80"]["delta"],
                          **{k:sum(int(x[k]) for x in events) for k in flip_keys}))
        path=root/f"actions_{step:05d}.csv"
        if path.exists():
            decisions=_records(path,step,16)
            for item in decisions:
                na,nd,aa,ad,va,vd=[int(item[k]) for k in act_keys]
                if not (0<=aa<=na and 0<=ad<=nd and (va,vd)==changes[item["case"]]):
                    raise ValueError("Action counts disagree with native mask differences")
            actions.append(dict(step=step,**{k:sum(int(x[k]) for x in decisions)
                                             for k in act_keys}))
    return edits, flips, actions


def generate(root:Path, demo:bool=False)->Path:
    """Only complete K1 evaluation sets qualify for selection. Return the Markdown path."""
    root = Path(root)
    cfg=json.loads((root/'config.json').read_text(encoding='utf-8'))
    if cfg['demo']!=demo: raise ValueError('Mode differs from frozen run config')
    if cfg['arm']!=ARM:
        raise ValueError('Expected a K1 run')
    if not root.is_dir():
        raise FileNotFoundError(root)
    steps = (1,2) if demo else STEPS
    raw = {}
    for s in (0,*steps):
        p = root / f"val_{s:05d}.csv"
        if p.exists():
            raw[s] = _read(p,demo)
    if raw and 0 not in raw:
        raise ValueError("Missing V90k replay")
    if raw and any(set(x)!=set(next(iter(raw.values()))) for x in raw.values()):
        raise ValueError("Validation files use different metric lists")
    metrics = list(next(iter(raw.values()))) if raw else list(METRICS)
    draws = np.random.default_rng(2026).integers(0,len(IDS),size=(10000,len(IDS)))
    scores, cases, summary, groups = {}, [], [], []
    for s,x in raw.items():
        summary.append(dict(arm=ARM if s else "V90k", step=s, n=len(IDS), demo=int(demo),
                            **{m:_avg(v) for m,v in x.items()},
                            **{m+"_sd":float(np.std(v,ddof=1)) for m,v in x.items()}))
        if not s or 0 not in raw:
            continue
        scores[s], paired_cases = _pairs(s,raw[0],x,draws)
        cases.extend(paired_cases)
        groups.extend(_groups(s,raw[0],x))
    choice = _select(raw,scores,steps,demo)
    md = _markdown(demo,summary,scores,choice,groups).replace("{ARM}",ARM)
    edits, flips, actions = ([], [], []) if demo else _diagnostics(root, raw, scores)
    if edits:
        md += "\n## 原网格改动合计\n\n"
        md += "| 步数 | 补对 | 新增误检 | 删对 | 新增漏检 | 分支新增 | 分支跌落 | 其中原覆盖 ≥90% |\n"
        md += "|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        for fl in flips:
            t = fl["step"]
            stats = [sum(r[k] for r in edits if r["step"]==t)
                     for k in ("fix_fn","new_fp","fix_fp","new_fn")]
            values = [t,*stats,fl["gained"],fl["lost"],fl["lost_from_90_to_100"]]
            md += "| " + " | ".join(map(str,values)) + " |\n"
        md += "\n前四项为体素总数，后三项为分支总数。BDR80 按患者等权平均。\n"
    dest = root/"report"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest,prefix=".pending-") as tmp:
        tmp = Path(tmp)
        _write(tmp/"validation.csv",summary,["arm","step","n","demo",*metrics,*(m+"_sd" for m in metrics)])
        _write(tmp/"selection.csv",[choice],list(choice))
        _write(tmp/"paired.csv",[r for group in scores.values() for r in group.values()],PAIR_KEYS)
        _write(tmp/"case_deltas.csv",cases,CASE_KEYS)
        _write(tmp/"direction_groups.csv",groups,GROUP_KEYS)
        for name, entries in (("regions.csv",edits),("branch_summary.csv",flips),
                              ("actions_summary.csv",actions)):
            if entries:
                _write(tmp/name,entries,list(entries[0]))
        (tmp/"REPORT.md").write_text(md,encoding="utf-8")
        for p in tmp.iterdir():
            os.replace(p,dest/p.name)
    return dest/"REPORT.md"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--demo",action="store_true")
    args=parser.parse_args()
    print(generate(args.root,args.demo))
