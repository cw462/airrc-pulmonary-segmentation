#!/usr/bin/env python3
"""PARSE2022 F2+/G1/G1D 只读诊断。无需重新训练或推理。仅限 val16。
使用 F23 环境和原有 PYTHONPATH。RUN 为含 G1、G1D、F2plus 子目录的结果根目录，
SRC 为含 val_v2.py 的工程目录。
python PARSE2022_ZeroTrain_Audit.py --run "$RUN" --src "$SRC"
--out 可指定全新输出目录。默认在 RUN 下创建不重复的诊断目录。
有多个历史运行时按 V 和正式轮次的逐例 Dice 核对。不要修改阈值、训练或读取测试集。
诊断结果见 REPORT.md。所有使用真值挑选的上限只用来排除研究路线。
"""
import argparse
import csv
import datetime
import os
from pathlib import Path
import sys
import numpy as np

COMMON=(2000,4000,6000,8000,10000)
EXTRA=(500,1000,1500,2500,3000)
ARMS=('F2plus','G1','G1D')
CODES=tuple('V%02d'%i for i in range(1,17))
count=np.count_nonzero
TARGET=88.
RADIUS=1.6


def writecsv(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        table=list(csv.DictReader(f))
    if len(table)!=16 or set(r['case'] for r in table)!=set(CODES):
        raise ValueError('需要完整的 V01 至 V16 无重复记录')
    a={r['case']:float(r['dice']) for r in table}
    if not all(0<=x<=100 for x in a.values()):
        raise ValueError('逐例分数无效')
    return a


def readmask(path,grid=None):
    import SimpleITK as sitk
    im=sitk.ReadImage(str(path))
    if im.GetDimension()!=3 or im.GetNumberOfComponentsPerPixel()!=1:
        raise ValueError('需要三维单通道掩膜')
    meta=(im.GetSize(),im.GetOrigin(),im.GetDirection(),im.GetSpacing())
    if grid is not None and any(not np.allclose(a,b,atol=1e-5,rtol=0) for a,b in zip(grid,meta)):
        raise ValueError('物理网格不一致')
    a=sitk.GetArrayViewFromImage(im)
    for k in range(0,len(a),16):
        slab=a[k:k+16]
        if not np.all((slab==0)|(slab==1)):
            raise ValueError('只接受 0/1 硬掩膜')
    return a.astype(bool),meta


def near(y,flat,spacing):
    """For changed voxels only. Exists a voxel of the opposite GT class within 1.6 mm."""
    spacing=np.asarray(spacing,float)
    if spacing.shape!=(3,) or not np.all(np.isfinite(spacing)&(spacing>0)):
        raise ValueError('间距无效')
    radius=np.floor(RADIUS/spacing+1e-9).astype(int)
    if np.prod(2*radius+1)>50000:
        raise ValueError('检查物理单位')
    offsets=[np.asarray(q)-radius for q in np.ndindex(tuple(2*radius+1))]
    offsets=sorted((q for q in offsets if np.any(q) and np.linalg.norm(q*spacing)<=RADIUS+1e-8),
                   key=lambda q:np.linalg.norm(q*spacing))
    out=np.zeros(len(flat),bool)
    for start in range(0,len(flat),100000):
        s=slice(start,start+100000)
        c=np.array(np.unravel_index(flat[s],y.shape)).T
        t=y.ravel()[flat[s]]
        for q in offsets:
            idx=np.flatnonzero(~out[s])
            if not len(idx): break
            p=c[idx]+q
            valid=np.all((p>=0)&(p<np.asarray(y.shape)),axis=1)
            out[s][idx[valid]]=y[tuple(p[valid].T)]!=t[idx[valid]]
    return out


def transitions(y,v,u,spacing):
    """Decompose patient Dice delta exactly. Only changes on the original grid can contribute."""
    idx=np.flatnonzero(v!=u)
    close=near(y,idx,spacing)
    t=y.ravel()[idx]
    positive=u.ravel()[idx]
    tp0=int(count(v&y))
    den0=int(count(y)+count(v))
    den1=int(count(y)+count(u))
    d0=2.*tp0/den0
    d1=2.*int(count(u&y))/den1
    rows=[]
    for group,take in [('within_1p6mm',close),('beyond_1p6mm',~close)]:
        a=int(count(take & t & positive))
        b=int(count(take & ~t & positive))
        c=int(count(take & ~t & ~positive))
        e=int(count(take & t & ~positive))
        change=100*((2.-d0)*(a-e)-d0*(b-c))/den1
        rows.append(dict(region=group,fix_fn=a,new_fp=b,fix_fp=c,new_fn=e,
                         delta_fp_ml=(b-c)*np.prod(spacing)/1000.,
                         delta_fn_ml=(e-a)*np.prod(spacing)/1000.,dice_contribution_pp=change))
    if abs(sum(r['dice_contribution_pp'] for r in rows)-100*(d1-d0))>1e-8:
        raise ValueError('区域分解未闭合')
    return rows


def upper(gt_count,tp,pred,fn_fixed,fp_fixed):
    """Only correct V mistakes for which at least one of the other predictions agrees with GT."""
    return 200.*(tp+fn_fixed)/(gt_count+pred+fn_fixed-fp_fixed)


def describe(r):
    return '%s +%d'%r


def audit_cases(keys,labels,root):
    keys=list(keys)
    if len(keys)!=16 or len(set(keys))!=16 or any(Path(k).name!=k or k in ('.','..','') for k in keys):
        raise ValueError('必须使用原始 16 例清单')
    def maskfolder(a,s):
        return root/a/('validation_%05d'%s)/'masks'
    def complete(q):
        return all((maskfolder(*q)/(k+'.nii.gz')).is_file() for k in keys)
    baseline=('G1',0) if complete(('G1',0)) else ('F2plus',0)
    if not complete(baseline):raise FileNotFoundError('缺少验证集 0 步原始预测')
    required=[(a,s) for a in ARMS for s in COMMON]
    absent=[describe(q) for q in required if not complete(q)]
    if absent:raise FileNotFoundError('未找到正式轮硬掩膜，不能计算完整上限。请先核对原归档目录。'+str(absent))
    more=[('F2plus',s) for s in EXTRA]
    include_extra=all(complete(q) for q in more)
    qs=required+(more if include_extra else [])
    refs={q:metrics_csv(root/q[0]/('val_%05d.csv'%q[1])) for q in [baseline]+qs}
    if abs(np.mean(list(refs[baseline].values()))-87.67271588015737)>.01:
        raise ValueError('这不是预期的 V90k 同卡基线')
    pools={'selected3':{('G1',6000),('G1D',6000),('F2plus',2000)},
           'F2plus_4k':{('F2plus',4000)},'formal15':set(required)}
    if include_extra:pools['all20']=set(qs)
    summary=[]
    regions=[]
    for code,k in zip(CODES,keys):
        print('audit',code,flush=True)
        y,grid=readmask(labels/(k+'.nii.gz'))
        spacing=grid[3][::-1]
        v,_=readmask(maskfolder(*baseline)/(k+'.nii.gz'),grid)
        g,p,tp=int(count(y)),int(count(v)),int(count(y&v))
        if not g or not p:raise ValueError('空标签或空模型')
        base=upper(g,tp,p,0,0)
        if abs(base-refs[baseline][code])>1.e-5:raise ValueError('V90k 逐例得分不一致 '+code)
        wrong=(v!=y)
        fg=y[wrong]
        hit={name:np.zeros(len(fg),bool) for name in pools}
        top={name:base for name in pools}
        g1=None
        for q in qs:
            u,_=readmask(maskfolder(*q)/(k+'.nii.gz'),grid)
            dice=200.*int(count(y&u))/(g+int(count(u)))
            if abs(dice-refs[q][code])>1.e-5:raise ValueError('逐例顺序或预测不一致 '+code+' '+describe(q))
            good=u[wrong]==fg
            for name,options in pools.items():
                if q in options:
                    hit[name]|=good
                    top[name]=max(top[name],dice)
            if q in [('F2plus',2000),('F2plus',4000),('G1',6000),('G1D',6000)]:
                for r in transitions(y,v,u,spacing):
                    regions.append(dict(case=code,contrast=describe(q)+' vs V',**r))
                if q==('G1',6000):g1=u
                if q==('G1D',6000):
                    for r in transitions(y,g1,u,spacing):
                        regions.append(dict(case=code,contrast='G1D +6000 vs G1 +6000',**r))
            del u
        for name,correctable in hit.items():
            fn=int(count(correctable&fg))
            fp=int(count(correctable&~fg))
            cap=upper(g,tp,p,fn,fp)
            if cap+1e-7<top[name] or cap>100.+1e-7:
                raise ValueError('候选上限核对失败')
            summary.append(dict(case=code,pool=name,v_dice=base,whole_case_upper=top[name],
                voxel_upper=cap,oracle_gain_pp=cap-base,
                correctable_fn_voxels=fn,correctable_fp_voxels=fp,
                common_fn_ml=(g-tp-fn)*np.prod(spacing)/1000.,
                common_fp_ml=(p-tp-fp)*np.prod(spacing)/1000.))
        del y,v,g1,wrong
    return summary,regions


def report(out,summary,regions):
    def avg(rows,k):return float(np.mean([r[k] for r in rows]))
    text=['# PARSE2022 验证集的可纠正空间','','以下值用真值计算，仅诊断。不能用作分割成绩、独立测试、选患者或路由规则。每组含 V90k，分数为逐例 Dice 百分数的等权均值。','',
        '| 候选范围 | V90k | 逐例任选一个的上限 | 逐体素任选的上限 | 全部都漏的体积 mL/例 | 全部都误检的体积 mL/例 |',
        '|---|---:|---:|---:|---:|---:|']
    caps={}
    for key in dict.fromkeys(r['pool'] for r in summary):
        rows=[r for r in summary if r['pool']==key]
        caps[key]=avg(rows,'voxel_upper')
        fields=['v_dice','whole_case_upper','voxel_upper','common_fn_ml','common_fp_ml']
        text+=['| '+key+' | '+' | '.join('%.5f'%avg(rows,k) for k in fields)+' |']
    text+=['','selected3 包括 F2+ 2k、G1 6k、G1D 6k。formal15 包括五个公共轮次的三类输出，all20 还包括 F2+ 五个早期轮。若早期掩膜不全就不报 all20。F2plus_4k 仅比较 4k 与 V。','']
    last='all20' if 'all20' in caps else 'formal15'
    if caps[last]<=TARGET:
        text+=[last+' 的逐体素理想值仍不超过 88%。停止只在这些硬掩膜的分歧位置选取标签的路线，需要引入能改动共同错误的新信息。']
    else:
        text+=[last+' 的逐体素理想值超过 88%，这只能说明不能排除局部纠错。验证真值不可用于训练或推理。']
    gain=caps[last]-avg(summary,'v_dice')
    if gain>0:
        text+=['达到 88%% 至少需要利用上述理想 Dice 改善空间的 %.1f%%。这不是需要改对的体素比例。'%(100*(TARGET-avg(summary,'v_dice'))/gain)]
    text+=['','上述上限未加 BDR80、HD95 约束，不适用于概率图融合、新模型或允许改动所有候选一致位置的方法。','',
           '## 哪些区域决定 Dice','','以真值相反类别体素中心的最小物理距离分层，≤1.6 mm 为边界带。分层仅作分析。两列贡献之和等于平均 Dice 变化，单位为百分点。','',
           '| 对照 | 边界带贡献 | 其余贡献 | 总变化 | 边界带 FN 变化 mL/例 | 其余 FN 变化 mL/例 |',
           '|---|---:|---:|---:|---:|---:|']
    for pair in dict.fromkeys(r['contrast'] for r in regions):
        a,b=([r for r in regions if r['contrast']==pair and r['region']==j] for j in ('within_1p6mm','beyond_1p6mm'))
        x,z=avg(a,'dice_contribution_pp'),avg(b,'dice_contribution_pp')
        text+=['| %s | %+.6f | %+.6f | %+.6f | %+.5f | %+.5f |'%(pair,x,z,x+z,avg(a,'delta_fn_ml'),avg(b,'delta_fn_ml'))]
    text+=['','每例某区域贡献为 100 × [(2−D₀)ΔTP − D₀ΔFP] / (预测前景数 + 真值前景数)，D₀ 用参照的 0–1 Dice。边界带包含部分细血管，不能等同于粗血管外缘。','',
        '只读分析，无模型更新。每个掩膜已按代号与原始未舍入 Dice 进行核对。临床或方法学结论仍需独立数据。']
    out.mkdir(parents=True,exist_ok=False)
    writecsv(out/'upper_by_case.csv',summary)
    writecsv(out/'edit_regions.csv',regions)
    (out/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('\n'.join(text),flush=True)
    print('Output',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--src',type=Path,required=True)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    src=a.src.resolve()
    sys.path.insert(0,str(src))
    import val_v2 as v
    if Path(v.__file__).resolve()!=src/'val_v2.py':raise ValueError('原始 val_v2.py 与 --src 不匹配')
    val=list(v.SPLIT['val'])
    if val!=list(v.VAL) or set(val)&(set(v.SPLIT['train'])|set(v.SPLIT['test'])):
        raise ValueError('划分或排序不一致')
    out=a.out or (a.run/('zero_train_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    if out.exists():raise FileExistsError('请使用新的诊断输出目录')
    report(out,*audit_cases(val,Path(v.LABELS),a.run.resolve()))


if __name__=='__main__':
    main()
