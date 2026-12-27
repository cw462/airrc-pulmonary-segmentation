"""Summarize H2 and H3 independently, using each arm's own same-device V90k.
Only freshly generated numeric summaries and anonymized IDs are exported.
No images, historical checkpoints, logs, file paths, source IDs or API calls.
"""
import csv
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np

from .report import CORE, IDS, METRICS, NAMES, STEPS, UNITS, generate, _avg, _read, _write

ARMS = ("H2", "H3")
REGIONS = ("within_1p6mm", "beyond_1p6mm")
COUNTS = ("fix_fn", "new_fp", "fix_fp", "new_fn")
VALUES = ("dice_contribution_pp", "delta_fp_ml", "delta_fn_ml")
STATUS = {"incomplete":"缺轮，暂不选模", "demo":"合成演练", "target":"均值达标，待复核",
          "stop":"停止本配置", "progress":"开发进展，未超过 88%"}
TRAIN = ("step","seconds","peak_MiB","lr_first","lr_last","base","guard","main_grad","amp_retries",
         "seg_dice_loss","seg_bce","path_floor","center_floor","bg_guard","guard_warm",
         "aux_center","aux_valid_patches","aux_loss","band_inner","band_outer","orient_ce",
         "orient_cells","orient_agreement","warm","distance_mae_inner","distance_mae_outer",
         "distance_valid_patches","band_voxels")
REPORT_FILES = ("REPORT.md","selection.csv","paired.csv","case_deltas.csv","direction_groups.csv","validation.csv")


def _rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        cols=reader.fieldnames or []
        if len(set(cols))!=len(cols):
            raise ValueError("Duplicate CSV columns")
        return list(reader)


def _numbers(row,keys):
    values={k:float(row[k]) for k in keys}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite numeric field")
    return values


def _training(path):
    rows=_rows(path)
    out=[]
    for row in rows:
        vals=_numbers(row,[k for k in TRAIN if k in row])
        step=vals["step"]
        if not step.is_integer() or not 0<step<=10000 or out and step<=out[-1]["step"]:
            raise ValueError("Bad training step")
        vals["step"]=int(step)
        out.append(vals)
    return out


def _regions(path,arm,step,v,u):
    """One pair of zones per patient. Confirm the decomposition against the paired masks."""
    pairs={}
    for row in _rows(path):
        code,region=row["case"],row["region"]
        if (code not in IDS or region not in REGIONS or int(row["step"])!=step
                or (code,region) in pairs):
            raise ValueError("Wrong patient, step, region, or duplicate")
        vals=_numbers(row,VALUES+COUNTS)
        for k in COUNTS:
            if not vals[k].is_integer() or vals[k]<0:
                raise ValueError("Noninteger or negative voxel count")
            vals[k]=int(vals[k])
        pairs[code,region]=dict(arm=arm,step=step,case=code,region=region,**vals)
    if len(pairs)!=2*len(IDS):
        raise ValueError("Incomplete region pairs")
    for idx,code in enumerate(IDS):
        for field,metric in zip(VALUES,("dice","fp_ml","fn_ml")):
            if metric not in u:
                continue
            measured=sum(pairs[code,j][field] for j in REGIONS)
            if not math.isclose(measured, u[metric][idx]-v[metric][idx], rel_tol=0.,abs_tol=1.e-5):
                raise ValueError("Region contributions inconsistent with paired masks")
    means=[]
    for region in REGIONS:
        means.append(dict(arm=arm,step=step,region=region,n=len(IDS),
            **{k:_avg([pairs[i,region][k] for i in IDS]) for k in VALUES},
            **{k+"_voxels":sum(pairs[i,region][k] for i in IDS) for k in COUNTS}))
    return list(pairs.values()),means


def _baseline(replays):
    result=[]
    for m in METRICS:
        a,b=(replays.get(k,{}).get(m) for k in ARMS)
        if a is None and b is None:
            continue
        r=dict(metric=m,unit="%" if UNITS[m]=="pp" else UNITS[m],
               H2_v_mean="" if a is None else _avg(a), H3_v_mean="" if b is None else _avg(b),
               max_abs_diff="",different_cases="",max_case="")
        if a is not None and b is not None:
            delta=np.abs(a-b)
            r.update(max_abs_diff=float(delta.max()),different_cases=int(np.count_nonzero(delta)),
                     max_case=IDS[int(delta.argmax())] if delta.max() else "")
        result.append(r)
    return result


def _page(demo,choices,rounds,base,region_rows,notes):
    title="合成演练 · 禁止作为实验成绩" if demo else "PARSE2022 · H2 和 H3 单种子开发结果"
    lines=["# "+title,"", "两组独立对照各自所在设备重测的 V90k。两组使用相同病例，不能当作两个独立随机种子。",
           "", "## 选模与固定终点", "",
           "| 组别 | 状态 | 选中步数 | 选中 Dice (%) | ΔDice (pp) | ΔBDR80 (pp) | ΔHD95 (mm) | 固定终点 Dice (%) |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        row=choices.get(arm)
        status=STATUS[row["status"]] if row else "无可用验证记录"
        if row and row["missing_steps"]:
            status+="，缺 "+row["missing_steps"]
        def show(k,sign=False):
            if not row or not row[k]:
                return "—"
            return f"{float(row[k]):+.6f}" if sign else f"{float(row[k]):.6f}"
        last=rounds.get(arm,{}).get(2 if demo else 10000)
        fixed=f"{float(last['dice']):.6f}" if last else "—"
        chosen=(row or {}).get("selected_step") or "—"
        lines.append(f"| {arm} | {status} | {chosen} | {show('selected_dice')} | "
                     f"{show('delta_dice_pp',True)} | {show('delta_bdr80_pp',True)} | "
                     f"{show('delta_hd95_mm',True)} | {fixed} |")
    if not demo:
        lines+=["","每组仅从 2k、4k、6k、8k、10k 五个完整轮次中，按未舍入平均 Dice 最高且同分取早的规则选一次。"
                "入选轮的 Dice 须高于本机 V 且严格超过 88%，BDR80 不下降、HD95 不增加。固定终点为 10k。"
                "若缺轮则不选模，未满足约束时不回选其他轮次。"]
    lines+=["","## 基线一致性","","| 指标 | H2 设备 V | H3 设备 V | 逐例最大绝对差 |",
            "|---|---:|---:|---:|"]
    for row in base:
        if row["metric"] not in CORE:
            continue
        cells=["—" if row[k]=="" else f"{row[k]:.7f}" for k in ("H2_v_mean","H3_v_mean","max_abs_diff")]
        lines.append(f'| {NAMES[row["metric"]]} ({row["unit"]}) | '+" | ".join(cells)+" |")
    comparable=[r for r in base if r["max_abs_diff"]!=""]
    if not comparable:
        lines+=["", "尚缺同设备重测基线，不能核对两份 V90k。"]
    elif any(r["different_cases"] for r in comparable):
        lines+=["", "两份 V90k 存在患者级差异。各组内保持原配对，锁定前用同一设备和精度复核。"]
    else:
        lines+=["",f"{len(comparable)} 项可比指标的两个基线在 16 例上逐例一致。"]
    lines+=["","## 1.6 mm 真值边界带内外","","每一对贡献的和等于该轮相对本机 V 的 Dice 差。"
            "误检、漏检按候选减本机 V，负数表示体积减少。边界带也可能覆盖细支，不能由此判断管径。",
            "", "| 组别 | 步数 | 区域 | ΔDice 贡献 (pp) | ΔFP (mL/例) | ΔFN (mL/例) | 补对 / 误补 | 删对 / 误删 |",
            "|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in region_rows:
        zone="带内" if r["region"]==REGIONS[0] else "带外"
        lines.append(f"| {r['arm']} | {r['step']} | {zone} | {r['dice_contribution_pp']:+.6f} | "
                     f"{r['delta_fp_ml']:+.5f} | {r['delta_fn_ml']:+.5f} | "
                     f"{r['fix_fn_voxels']} / {r['new_fp_voxels']} | {r['fix_fp_voxels']} / {r['new_fn_voxels']} |")
    if not region_rows:
        lines+=["", "暂无可核对的分区表。"]
    lines+=["", "补对、误补、删对和误删为 16 例体素数之和。Dice 和体积变化按患者等权平均。"]
    if notes:
        lines+=["","## 文件核查","",*["- "+n for n in notes]]
    lines+=["","## 解释限制","", "分组报告给出相对各自 V90k 的患者配对差、95% 区间和去一例敏感性。"
            "区间含零不能宣称优势成立。多次比较和选模偏差未经校正。"
            "达标只代表单种子验证集的均值，不能证明跨种子、独立测试或公开基准领先。"]
    return "\n".join(lines)+"\n"


def summarize(root:Path,demo:bool=False)->Path:
    """Regenerate one report per present arm and an allow-listed local summary ZIP."""
    root=Path(root)
    flag=root/"run_type.json"
    if flag.exists() and json.loads(flag.read_text(encoding="utf-8"))["demo"]!=demo:
        raise ValueError("Wrong study type for this output directory")
    steps=(1,2) if demo else STEPS
    notes,regions,edits=[],[],[]
    choices,rounds,replays,training={},{},{},{}
    for arm in ARMS:
        src=root/arm
        if not any((src/f"val_{s:05d}.csv").is_file() for s in (0,*steps)):
            continue
        try:
            config=src/"config.json"
            if config.is_file():
                meta=json.loads(config.read_text(encoding="utf-8"))
                if meta.get("demo",demo)!=demo or meta.get("arm",arm)!=arm:
                    raise ValueError("Wrong arm or demo flag")
            folder=generate(src,demo,arm).parent
            rows={int(r["step"]):r for r in _rows(folder/"validation.csv")}
            chosen=_rows(folder/"selection.csv")[0]
            if 0 in rows:
                replays[arm]=_read(src/"val_00000.csv",demo)
        except (OSError,ValueError,KeyError,IndexError,TypeError,csv.Error):
            notes.append(f"{arm} 验证文件或试验标记无效。该组未汇总，请核查原始输出。")
            continue
        rounds[arm],choices[arm]=rows,chosen
        if (src/"training.csv").is_file():
            try:
                training[arm]=_training(src/"training.csv")
            except (OSError,ValueError,KeyError,TypeError,csv.Error):
                notes.append(f"{arm} 训练统计格式异常，已排除。")
        for s in steps:
            if s not in rows or arm not in replays:
                continue
            path=src/f"edit_regions_{s:05d}.csv"
            if not path.is_file():
                if not demo:
                    notes.append(f"{arm} +{s} 缺少分区记录。")
                continue
            try:
                detail,means=_regions(path,arm,s,replays[arm],_read(src/f"val_{s:05d}.csv",demo))
                regions.extend(means)
                edits.extend(detail)
            except (OSError,ValueError,KeyError,TypeError,csv.Error):
                notes.append(f"{arm} +{s} 分区记录缺失或贡献未闭合，已排除该分区表。")
    baseline=_baseline(replays)
    md=_page(demo,choices,rounds,baseline,regions,notes)
    bundle="SYNTHETIC_H23_ONLY.zip" if demo else "PARSE2022_H23_results.zip"
    with tempfile.TemporaryDirectory(dir=root,prefix=".overview-") as folder:
        stage=Path(folder)
        (stage/"REPORT.md").write_text(md,encoding="utf-8")
        _write(stage/"baseline.csv",baseline,["metric","unit","H2_v_mean","H3_v_mean",
                                             "max_abs_diff","different_cases","max_case"])
        _write(stage/"regions.csv",regions,["arm","step","region","n",*VALUES,*(k+"_voxels" for k in COUNTS)])
        _write(stage/"edit_regions.csv",edits,["arm","step","case","region",*VALUES,*COUNTS])
        files=["REPORT.md","baseline.csv","regions.csv","edit_regions.csv"]
        with zipfile.ZipFile(stage/bundle,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for file in files:
                z.write(stage/file,file)
            for arm in choices:
                for file in REPORT_FILES:
                    z.write(root/arm/"report"/file,f"{arm}/{file}")
                if training.get(arm):
                    clean=stage/(arm+"_training.csv")
                    _write(clean,training[arm],list(training[arm][0]))
                    z.write(clean,f"{arm}/training.csv")
        for file in [*files[1:],bundle,"REPORT.md"]:
            os.replace(stage/file,root/file)
    return root/"REPORT.md"
