"""Validation-only audit. No thresholds, loss updates or inference decisions use these labels."""
import csv
import numpy as np

KEYS=("fix_fn","new_fp","fix_fp","new_fn")


def transitions(reference, candidate, truth, spacing):
    """Count changes in blocks to keep the RAM footprint small for large CT volumes."""
    if reference.shape!=candidate.shape or truth.shape!=candidate.shape or truth.ndim!=3:
        raise ValueError('Mismatched edit grids')
    total=np.zeros(4,np.int64)
    for s in range(0,len(reference),12):
        sl=slice(s,s+12)
        v,u,y=[m[sl].astype(bool,copy=False) for m in (reference,candidate,truth)]
        add,remove=u & ~v,v & ~u
        total += [np.count_nonzero(add & y), np.count_nonzero(add & ~y),
                  np.count_nonzero(remove & ~y),np.count_nonzero(remove & y)]
    return dict(zip(KEYS,map(int,total)),voxel_ml=float(np.prod(spacing))/1000.)


def analyze(root,raw,bases,ids):
    """Post hoc strata fixed by the frozen V of that device. Safe on partial results."""
    rows,groups=[],[]
    for arm,rounds in raw.items():
        v=bases[arm]
        if not {'fp_ml','fn_ml'}.issubset(v):
            continue
        flags=np.sign(v['fp_ml']-v['fn_ml'])
        for step,u in rounds.items():
            if not {'fp_ml','fn_ml'}.issubset(u):
                continue
            refs=[('V90k',v)]
            if arm=='G1D' and step in raw['G1']:
                refs.append(('G1',raw['G1'][step]))
            path=root/arm/f'edits_{step:05d}.csv'
            edits={}
            if path.is_file():
                with path.open(encoding='utf-8-sig') as f:
                    for r in csv.DictReader(f):
                        key=(r['reference'],r['case'])
                        if key in edits:
                            raise ValueError('Duplicate edit table row')
                        edits[key]={k:int(r[k]) for k in KEYS}
                        edits[key]['voxel_ml']=float(r['voxel_ml'])
            for refname,r in refs:
                for typ,idx in [('ALL',np.arange(len(ids))),('FP>FN',np.flatnonzero(flags>0)),
                                ('FN>FP',np.flatnonzero(flags<0)),('FP=FN',np.flatnonzero(flags==0))]:
                    if not len(idx):
                        continue
                    delta={k:(u[k]-r[k])[idx] for k in ['dice','bdr80','hd95','fp_ml','fn_ml']}
                    entry=dict(arm=arm,step=step,reference=refname,stratum=typ,n=len(idx),
                               dice_wins=int((delta['dice']>0).sum()),
                               **{'delta_'+k:float(a.mean()) for k,a in delta.items()})
                    for k in KEYS:
                        entry[k]=''
                    if edits:
                        ee=[edits[refname,ids[i]] for i in idx]
                        for k in KEYS:
                            entry[k]=sum(x[k] for x in ee)
                        if typ=='ALL':
                            for i,e in enumerate(ee):
                                for metric,change in (('fp_ml',e['new_fp']-e['fix_fp']),('fn_ml',e['new_fn']-e['fix_fn'])):
                                    if abs(change*e['voxel_ml']-delta[metric][i])>1e-4:
                                        raise ValueError("Inconsistent FP/FN units. Check unrounded original-grid mL.")
                                rows.append(dict(arm=arm,step=step,reference=refname,case=ids[i],**e))
                    groups.append(entry)
    lines=['','## 按基线错误方向复核','','分组仅供验证后解释。按本机 V90k 的误检与漏检体积比较，真值不进入推理。下表用固定终点，所有轮次见 direction_groups.csv。Δ 方向均为候选减参照。正确与错误编辑按体素汇总，Dice 按患者等权。','',
           '| 方法 vs 参照 | 基线分组 | Dice 提高例 | ΔDice (pp) | ΔBDR80 (pp) | ΔHD95 (mm) | 补对 / 误补 | 删对 / 误删 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in groups:
        if r['step']!=10000:
            continue
        edit=lambda x,y: f"{r[x]} / {r[y]}" if r[x]!='' else '—'
        lines.append(f"| {r['arm']} vs {r['reference']} | {r['stratum']} | {r['dice_wins']}/{r['n']} | "
                     f"{r['delta_dice']:+.4f} | {r['delta_bdr80']:+.4f} | {r['delta_hd95']:+.4f} | "
                     f"{edit('fix_fn','new_fp')} | {edit('fix_fp','new_fn')} |")
    if len(lines)>6:
        lines+=['','重点看 G1D 相对同轮 G1 能否减少误检偏多组的 FP、漏检偏多组的 FN，同时改善 Dice 并守住分支与边界。分组依赖基线误差，存在回归均值和样本量小的问题。']
        return rows,groups,'\n'.join(lines)+'\n'
    return rows,groups,''
