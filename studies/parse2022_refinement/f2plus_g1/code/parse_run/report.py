"""Read paired, original-grid PARSE val16 metrics; never load a model or access test data.

Run from the extracted package with: python -m parse_run.report RUN_ROOT
RUN_ROOT/{F2plus,G1}/val_00000.csv is each job's own V90k replay.
Optional RUN_ROOT/G1D/ reuses the G1 V90k replay and the common rounds.
Files for later steps follow val_02000.csv etc. Header: case,dice,bdr80,hd95
with V01..V16 as stable IDs, percentages in 0..100 and distances in mm.
Only predeclared metric names and case codes are copied to RUN_ROOT/report/.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import tempfile

import numpy as np


IDS = tuple(f"V{i:02d}" for i in range(1, 17))
ARMS = ("F2plus", "G1")
LABEL = {"F2plus": "F2+", "G1": "G1", "G1D": "G1D（优先复核）"}
CORE = ("dice", "bdr80", "hd95")
UP = ("dice", "bdr80", "cldice", "nsd", "tsens", "tprec")
METRICS = CORE + UP[2:] + ("fp_ml", "fn_ml", "longest_gap_mm", "missed_length_mm", "gaps_ge3mm")
UNIT = {m: ("pp" if m in UP else "mL" if m.endswith("_ml") else
            "count" if m == "gaps_ge3mm" else "mm") for m in METRICS}
PRETTY = dict(dice="Dice", bdr80="BDR80", hd95="HD95", cldice="clDice",
              nsd="NSD", tsens="Tsens", tprec="Tprec", fp_ml="FP", fn_ml="FN",
              longest_gap_mm="最长缺口", missed_length_mm="累计漏检长度", gaps_ge3mm="≥3 mm 缺口数")
COMMON = (2000, 4000, 6000, 8000, 10000)
EARLY = (500, 1000, 1500, 2000, 2500, 3000)


def _read(path):
    """Validate before interpreting row order. Discard all non-whitelisted fields."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames or []
        if len(set(names)) != len(names) or not {"case", *CORE}.issubset(names):
            raise ValueError(f"{path.name} requires unique columns case,dice,bdr80,hd95")
        rows = {}
        for row in reader:
            code = row["case"]
            if code not in IDS or code in rows or None in row:
                raise ValueError(f"{path.name} invalid or duplicate V01..V16 ID or malformed row")
            rows[code] = row
        if len(rows) != len(IDS):
            raise ValueError(f"{path.name} requires all 16 paired patient IDs")
    vectors = {}
    for m in METRICS:
        if m not in names:
            continue
        raw = [rows[k][m] for k in IDS]
        if m not in CORE and all(v in ("", None) for v in raw):
            continue
        try:
            x = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"{path.name} invalid numeric column {m}") from None
        if not np.all(np.isfinite(x)) or x.min() < 0 or (m in UP and x.max() > 100):
            raise ValueError(f"{path.name} out of range or missing {m}")
        if m in ("dice", "bdr80") and 0 < x.max() <= 1:
            raise ValueError(f"{path.name} check {m}: percentage points expected, e.g. 87.6")
        vectors[m] = x
    return vectors


def _mean(x):
    return math.fsum(x) / len(x)


def _pairs(arm, step, ref, obs, draws):
    stats, cases = {}, []
    for m in METRICS:
        if m not in ref or m not in obs:
            continue
        x, v = obs[m], ref[m]
        diff = x-v
        direction = 1 if m in UP else -1
        benefit = diff*direction
        lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
        loo = (math.fsum(diff)-diff)/(len(IDS)-1)
        worst = int(np.argmin(benefit))
        stats[m] = dict(arm=arm, step=step, metric=m, n=len(IDS),
                        direction="higher" if direction==1 else "lower",
                        delta_unit=UNIT[m], mean=_mean(x), v_mean=_mean(v),
                        delta=_mean(diff), lo95=lo, hi95=hi,
                        improved=int((benefit>0).sum()), tied=int((benefit==0).sum()),
                        declined=int((benefit<0).sum()),
                        worst_case=IDS[worst], worst_delta=diff[worst],
                        min_loo_delta=loo.min(), max_loo_delta=loo.max())
        for j, code in enumerate(IDS):
            cases.append(dict(arm=arm, step=step, case=code, metric=m,
                              value=x[j], v_value=v[j], delta=diff[j],
                              delta_unit=UNIT[m], loo_delta_without_case=loo[j]))
    return stats, cases


def _screen(stats):
    d, b, h = (stats[m] for m in CORE)
    joint = d["delta"] > 0 and b["delta"] >= 0 and h["delta"] <= 0
    target = joint and d["mean"] > 88.0
    confident = d["lo95"] > 0 and b["lo95"] >= 0 and h["hi95"] <= 0
    return int(joint), int(target), int(confident)


def _decide(arm, scores, baseline, planned, common, early):
    missing = [s for s in (0, *planned) if (s==0 and not baseline) or (s!=0 and s not in scores)]
    item = dict(arm=arm, status="incomplete", missing_steps=" ".join(map(str,missing)),
                selected_step="", exploratory_step="", fixed_final_step="",
                selected_dice="", delta_dice_pp="", delta_bdr80_pp="", delta_hd95_mm="",
                joint_point_pass="", target_pass="", simultaneous_direction_screen="",
                min_loo_dice_pp="")
    if missing:
        return item

    def best(steps):
        # Ascending steps and Python max retain the earliest equal maximum.
        return max(steps, key=lambda s: scores[s]["dice"]["mean"])

    s = best(common)
    d, b, h = (scores[s][m] for m in CORE)
    joint, target, intervals = _screen(scores[s])
    item.update(status="target" if target else "progress" if joint else "stop",
                selected_step=s, exploratory_step=best(early) if early else "",
                fixed_final_step=common[-1], selected_dice=d["mean"],
                delta_dice_pp=d["delta"], delta_bdr80_pp=b["delta"], delta_hd95_mm=h["delta"],
                joint_point_pass=joint, target_pass=target,
                simultaneous_direction_screen=intervals, min_loo_dice_pp=d["min_loo_delta"])
    return item


def _reference_table(bases):
    rows=[]
    for m in METRICS:
        left, right = (bases[a].get(m) for a in ARMS)
        if left is None and right is None:
            continue
        item = dict(metric=m, delta_unit=UNIT[m],
                    F2plus_v_mean="" if left is None else _mean(left),
                    G1_v_mean="" if right is None else _mean(right),
                    abs_mean_diff="", max_abs_case_diff="", case_of_max_diff="")
        if left is not None and right is not None:
            gap = abs(left-right)
            i = int(np.argmax(gap))
            item.update(abs_mean_diff=abs(_mean(left)-_mean(right)),
                        max_abs_case_diff=gap[i], case_of_max_diff=IDS[i])
        rows.append(item)
    return rows


def _headline(decisions, simulation):
    if simulation:
        return "此页只检查数据流和评估逻辑，不能用于挑选真实模型。"
    if any(r["status"]=="incomplete" for r in decisions):
        return "尚有预定轮次未完成，暂不作两组的最终判断。"
    valid=[r for r in decisions if r["target_pass"]]
    if not valid:
        passed=[LABEL[r["arm"]] for r in decisions if r["joint_point_pass"]]
        if not passed:
            return "两组均未同时提高 Dice、保持 BDR80 和 HD95，暂停晋级。"
        return "、".join(passed)+" 相对 V 的三项均值过线，但 Dice 没有超过 88%，暂不进入独立测试。"
    highest=max(r["selected_dice"] for r in valid)
    top=[r for r in valid if r["selected_dice"]==highest]
    names="、".join(LABEL[r["arm"]] for r in top)
    return names+" 达到开发目标。优先复核"+("这两组同分候选。" if len(top)>1 else "该组在同设备上的表现。")


def _direction_pairs(decisions, raw, common, draws):
    """Separate comparison so G1D never changes either primary arm's decision."""
    steps = {r["arm"]:r["selected_step"] for r in decisions}
    if "G1D" not in steps:
        return []
    checks = [("same_step",s,s) for s in common if s in raw["G1D"] and s in raw["G1"]]
    if steps["G1D"] and steps["G1"]:
        checks.append(("selected",steps["G1D"],steps["G1"]))
    rows = []
    for mode,s,t in checks:
        diff,_ = _pairs("G1D",s,raw["G1"][t],raw["G1D"][s],draws)
        for r in diff.values():
            r = dict(r)
            r["reference_mean"] = r.pop("v_mean")
            rows.append(dict(comparison=mode,reference="G1",reference_step=t,**r))
    return rows


def _markdown(decisions, all_scores, bases, refrows, simulation, contrasts):
    title="合成测试 · 不能用作实验成绩" if simulation else "PARSE2022 肺动脉分割 · 单种子验证"
    primary=[r for r in decisions if r["arm"] in ARMS]
    lines=["# "+title, "", "**两条基础路线的结果　"+_headline(primary,simulation)+"**", "",
           "各组以本机 V90k 为参照。目标为 Dice 严格超过 88%，且 BDR80 不下降、HD95 不增加。",
           "所有判定都使用未舍入的数值。表中为患者等权均值，Dice 与 BDR80 用 %，差值用百分点。HD95 及其差值用 mm。", "",
           "## 公共轮次选模", "",
           "| 组别 | 选中步数 | Dice ↑ | ΔDice | BDR80 ↑ | ΔBDR80 | HD95 ↓ | ΔHD95 | 均值判断 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    status={"target":"三项目标达成","progress":"三项均值过线，未超过 88%","stop":"不晋级"}
    for item in decisions:
        arm, s = item["arm"], item["selected_step"]
        if not s:
            lines.append(f'| {LABEL[arm]} | — | — | — | — | — | — | — | 缺少 {item["missing_steps"]} 步，暂不选模 |')
            continue
        row="".join(f' {all_scores[arm][s][m]["mean"]:.5f} | {all_scores[arm][s][m]["delta"]:+.5f} |' for m in CORE)
        lines.append(f'| {LABEL[arm]} | {s} |{row} {status[item["status"]]} |')
    lines.extend(["", "0 步代表 V90k 本机重测。各组预定评估完整后，仅在公共轮次按未舍入 Dice 选最高者，同分取早，随后检查另两项。"])
    if "G1D" in all_scores:
        lines.append("G1D 是同一条 G1 训练轨迹上的旁路读出，沿用 G1 设备的 V90k 基线，单独选轮并报告。它是优先复核的候选，不计为新种子。上方两组基础结果独立保留。")
    if not simulation:
        lines.extend(["公共轮次为 2k、4k、6k、8k、10k。F2+ 的 500 至 3,000 步早期最佳仅供探索，不能用于替换正式选中的轮次。"])
    lines.extend(["", "## V90k 两次重测", "",
                  "| 指标 | F2+ 设备 | G1 设备 | 均值绝对差 | 患者最大绝对差 |",
                  "|---|---:|---:|---:|---:|"])
    fmt = lambda v: "—" if v=="" else f"{v:.7f}"
    for r in refrows:
        if r["metric"] not in CORE:
            continue
        fields = ("F2plus_v_mean","G1_v_mean","abs_mean_diff","max_abs_case_diff")
        lines.append('| '+PRETTY[r['metric']]+' | '+' | '.join(fmt(r[k]) for k in fields)+' |')
    if not all(bases.values()):
        lines.extend(["", "基线尚不完整。跨设备差值留空。"])
    elif any(r["max_abs_case_diff"] not in ("",0) for r in refrows):
        lines.extend(["", "两份基线存在差异。候选在不同设备上推理时，锁定结果前请用同卡同精度复核。"])
    lines.extend(["", "## 各轮结果", "",
                  "| 组别 | 步数 | Dice ↑ | BDR80 ↑ | HD95 ↓ | 说明 |",
                  "|---|---:|---:|---:|---:|---|"])
    for item in decisions:
        arm=item["arm"]
        for s, stats in all_scores[arm].items():
            tags=[]
            if s==item["selected_step"]: tags.append("旁路选中" if arm=="G1D" else "正式选中")
            if s==item["exploratory_step"]: tags.append("早期探索最佳")
            if s==(2 if simulation else 10000): tags.append("固定终点")
            values=" | ".join(f'{stats[m]["mean"]:.5f}' for m in CORE)
            lines.append(f'| {LABEL[arm]} | {s} | {values} | {"、".join(tags)} |')
    for item in decisions:
        arm,s=item["arm"],item["selected_step"]
        if not s:
            continue
        lines.extend(["",f"## {LABEL[arm]} 选中轮与 V90k 的患者内差值", "",
                      "| 指标 | 均值差 [95% 区间] | 改善/持平/变差 | 相对最差病例及差值 | 去一例均值差范围 |",
                      "|---|---:|---:|---:|---:|"])
        for m,r in all_scores[arm][s].items():
            lines.append(f'| {PRETTY[m]} ({r["delta_unit"]}) | {r["delta"]:+.5f} [{r["lo95"]:+.5f}, {r["hi95"]:+.5f}] | '
                         f'{r["improved"]}/{r["tied"]}/{r["declined"]} | {r["worst_case"]} {r["worst_delta"]:+.5f} | '
                         f'[{r["min_loo_delta"]:+.5f}, {r["max_loo_delta"]:+.5f}] |')
        lines.append("")
        if item["status"]=="stop":
            why=[]
            if item["delta_dice_pp"]<=0: why.append("Dice 未提高")
            if item["delta_bdr80_pp"]<0: why.append("BDR80 下降")
            if item["delta_hd95_mm"]>0: why.append("HD95 增加")
            lines.append("本配置停止晋级，"+"、".join(why)+"。请结合最差病例检查误检、漏检与分支变化。")
        elif item["status"]=="progress":
            lines.append("保留为开发进展，Dice 尚未严格超过 88%。")
        else:
            lines.append("均值达到目标。先复核同卡结果及病例影响，锁定方案后再做配对多种子与独立测试确认。")
        if not item["simultaneous_direction_screen"]:
            lines.append("三项各自的 95% 区间未全部满足 Dice 下界 > 0、BDR80 下界 ≥ 0、HD95 上界 ≤ 0，不能据此宣称三项优势均已成立。")
        if item["delta_dice_pp"]>0 and item["min_loo_dice_pp"]<=0:
            lines.append("至少去掉一例后平均 Dice 增益消失，需优先复核病例依赖。")
    if contrasts:
        lines.extend(["", "## G1D 与 G1 的配对比较（探索）", "",
                      "每格为 G1D 减去 G1 的患者平均差及其 95% 区间。等步数行评估相同检查点上的旁路作用。各自选中行可能对应不同步数，不能单独归因于旁路。",
                      "", "| 比较 | G1D 步 | G1 步 | ΔDice (pp) | ΔBDR80 (pp) | ΔHD95 (mm) |",
                      "|---|---:|---:|---:|---:|---:|"])
        for mode,s,t in dict.fromkeys((r["comparison"],r["step"],r["reference_step"]) for r in contrasts):
            values = {r["metric"]:r for r in contrasts if r["comparison"]==mode and r["step"]==s}
            fields = " | ".join(f'{values[m]["delta"]:+.5f} [{values[m]["lo95"]:+.5f}, {values[m]["hi95"]:+.5f}]' for m in CORE)
            comparison="相同步数" if mode=="same_step" else "各自选中"
            lines.append(f"| {comparison} | {s} | {t} | {fields} |")
    if "G1D" in all_scores and not simulation:
        d=next(r for r in decisions if r["arm"]=="G1D")
        s=d["selected_step"]
        match={r["metric"]:r for r in contrasts if r["comparison"]=="same_step" and r["step"]==s}
        verdict="待同轮 G1 与 G1D 全部完成。"
        if s and match and all(r["status"]!="incomplete" for r in decisions if r["arm"]=="G1"):
            if d["status"]=="stop":
                verdict="G1D 未通过对 V 的三项均值要求，停止该配置。"
            elif match["dice"]["delta"]<=0 or match["bdr80"]["delta"]<0 or match["hd95"]["delta"]>0:
                verdict="相对同轮 G1 没有同时改善 Dice 并守住两项约束，暂不保留方向分支，单看 G1 的结果。"
            elif d["status"]=="target":
                verdict="G1D 达到均值目标且通过同轮比较。先按原设置复核和确认，尚不能宣布优于基线。"
            else:
                verdict="G1D 在同轮比较中有正向信号，但尚未突破 88%，先保留为开发结果。"
            if match["dice"]["lo95"]<=0<=match["dice"]["hi95"]:
                verdict+=" 同轮 Dice 的区间含零，旁路增益尚未确定。"
        lines[3:3]=["", "**优先候选 G1D**　"+verdict]
    lines.extend(["","## 解释范围","",
                  "16 例按统一代号配对。对每位患者计算候选减本机 V90k，以种子 2026 重采样患者 10,000 次，取 2.5% 与 97.5% 分位数。差值保留原符号，改善方向按指标定义。相对最差病例是改善最小者，若并列列出代号最早的一例。",
                  "区间只描述当前患者与当前权重下的波动，未校正选模、多指标或跨种子不确定性。仅凭验证集不能声称独立测试优势。"])
    return "\n".join(lines)+"\n"


def _csv(path,rows,fields):
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else fields)
        writer.writeheader()
        writer.writerows(rows)


def generate(root:Path, *, final_step=10000):
    """Summarize completed evaluations only. Missing rounds block selection for that arm.

    Use final_step=2 ONLY for the two-round synthetic smoke test. Returns REPORT.md path.
    CSVs are prepared in a temporary directory; the Markdown is committed last.
    """
    root=Path(root)
    if final_step not in (2,10000):
        raise ValueError("Expected 10000 or 2 (synthetic only)")
    simulation=final_step==2
    common=(1,2) if simulation else COMMON
    draws=np.random.default_rng(2026).integers(0,len(IDS),size=(10000,len(IDS)))
    decisions,paired,cases=[],[],[]
    all_scores,bases,raw={},{},{}
    arms=(*ARMS,"G1D") if (root/"G1D").is_dir() else ARMS
    for arm in arms:
        early=EARLY if arm=="F2plus" and not simulation else ()
        steps=sorted(set(common+early))
        directory=root/arm
        ref=directory/"val_00000.csv"
        if arm=="G1D":
            bases[arm]=bases["G1"]
            if ref.is_file() and bases[arm]:
                other=_read(ref)
                if any(not np.array_equal(other[k],bases[arm][k]) for k in CORE):
                    raise ValueError("G1D must reuse the original G1 baseline, not a different model")
        else:
            bases[arm]=_read(ref) if ref.is_file() else {}
        raw[arm]={}
        scores={}
        if bases[arm]:
            for s in steps:
                file=directory/f"val_{s:05d}.csv"
                if file.is_file():
                    raw[arm][s]=_read(file)
                    scores[s],patient_rows=_pairs(arm,s,bases[arm],raw[arm][s],draws)
                    paired.extend(scores[s].values())
                    cases.extend(patient_rows)
        decisions.append(_decide(arm,scores,bases[arm],steps,common,early))
        all_scores[arm]=scores
    refs=_reference_table(bases)
    contrasts=_direction_pairs(decisions,raw,common,draws)
    md=_markdown(decisions,all_scores,bases,refs,simulation,contrasts)
    from parse_run.edits import analyze
    changes,groups,extra=analyze(root,raw,bases,IDS)
    md+=extra
    dest=root/"report"
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest,prefix=".pending-") as tmp:
        tmp=Path(tmp)
        _csv(tmp/"direction_groups.csv",groups,["arm","step","reference","stratum","n"])
        _csv(tmp/"voxel_edits.csv",changes,["arm","step","reference","case","fix_fn","new_fp","fix_fp","new_fn","voxel_ml"])
        _csv(tmp/"selection.csv",decisions,[])
        _csv(tmp/"paired.csv",paired,["arm","step","metric","mean","delta","lo95","hi95"])
        _csv(tmp/"case_deltas.csv",cases,["arm","step","case","metric","value","v_value","delta"])
        _csv(tmp/"baseline.csv",refs,["metric","F2plus_v_mean","G1_v_mean","abs_mean_diff","max_abs_case_diff"])
        if "G1D" in arms:
            _csv(tmp/"g1d_vs_g1.csv",contrasts,["comparison","step","reference","reference_step","metric","delta","lo95","hi95"])
        (tmp/"REPORT.md").write_text(md,encoding="utf-8")
        if "G1D" in arms:
            os.replace(tmp/"g1d_vs_g1.csv",dest/"g1d_vs_g1.csv")
        else:
            (dest/"g1d_vs_g1.csv").unlink(missing_ok=True)
        for name in ("direction_groups.csv","voxel_edits.csv","baseline.csv","case_deltas.csv","paired.csv","selection.csv","REPORT.md"):
            os.replace(tmp/name,dest/name)
    return dest/"REPORT.md"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--final-step",type=int,choices=(2,10000),default=10000)
    args=parser.parse_args()
    print(generate(args.root,final_step=args.final_step))
