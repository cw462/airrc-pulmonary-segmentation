#!/usr/bin/env python3
"""H 系列及可选 I1 验证集只读诊断，直接复用本地 H1 评估环境与既有 NIfTI 掩膜。
python PARSE2022_H_Audit.py --src "$SRC" --h1-code "$H1_CODE" --old "$FG_RESULTS" --h1 "$H1_RESULTS"

SRC 含 val_v2.py。H1_CODE 含 site_local.py、surface1.py 和 PARSE2022_ZeroTrain_Audit.py。
FG_RESULTS 含 F2plus、G1、G1D，要求 20 份旧预测与基线齐全。
H1_RESULTS 是含 val_00000.csv 的目录，或其上一级。可追加 --h2 "$H2_RESULTS" --h3 "$H3_RESULTS" 或 --i1 "$I1_RESULTS"。
每次仅纳入本次启动前已有 val_XXXXX.csv 的完整正式轮。仅有第 0 步的 H2/H3 可省略。
用 --out 指定不存在的新目录。默认在当前目录创建带时间戳的报告目录。
不训练、不推理、不写原目录、不加载权重。仅原 val16。请只使用受信任的本地工程。
python PARSE2022_H_Audit.py --self-test 只需 numpy，使用合成数组核对公式。
"""
import argparse
import csv
import datetime
import importlib
import itertools
import math
import os
from pathlib import Path
import sys
import numpy as np

CODES = tuple('V%02d' % i for i in range(1, 17))
STEPS = (2000, 4000, 6000, 8000, 10000)
EXTRA = (500, 1000, 1500, 2500, 3000)
n = np.count_nonzero


def check(ok, message):
    if not ok:
        raise ValueError(message)


def mean(values):
    a = list(values)
    return math.fsum(a)/len(a)


def load_csv(root, step, need_full=True):
    path = root / ('val_%05d.csv' % step)
    with path.open(encoding='utf-8-sig', newline='') as f:
        data = list(csv.DictReader(f))
    check(len(data) == 16 and {r['case'] for r in data} == set(CODES),
          str(path) + ' 应有 V01 至 V16 各一条')
    fields = ['dice','bdr80','hd95'] if need_full else ['dice']
    out = {row['case']:{k:float(row[k]) for k in fields} for row in data}
    for row in out.values():
        for k,x in row.items():
            check(math.isfinite(x) and x >= 0 and (k=='hd95' or x<=100), '指标范围无效')
    if step == 0:
        check(abs(mean(r['dice'] for r in out.values()) - 87.6728)<.01, 'V90k 基线不匹配')
    return out


def mask_path(root, step, case):
    return root/('validation_%05d'%step)/'masks'/(case+'.nii.gz')


def score(y, p):
    return 200.*n(y & p)/(n(y)+n(p))


def directions(site, y, p, spacing):
    # 与 site_local._hd95 使用相同表面点和裁剪。顺序是 GT→预测、预测→GT。
    union = y | p
    box = []
    for axis in range(3):
        hit = np.flatnonzero(union.any(axis=tuple(j for j in range(3) if axis!=j)))
        box.append(slice(hit[0],hit[-1]+1))
    a,b = (site.surface_points(m[tuple(box)],spacing) for m in (y,p))
    return tuple(float(np.percentile(site.cKDTree(to).query(fr,workers=2)[0],95))
                 for fr,to in ((a,b),(b,a)))


def rate(site, graph, pred, recorded):
    # 直接调用本地原评分器，保留弧长求和顺序、分支排除标准及精确阈值。
    _, details = site.branch_coverages(graph, pred)
    valid = [b for b in details if not b['exclusion_reason']]
    check(len(valid)>0, '无有效参考分支')
    cov = np.asarray([b['coverage'] for b in valid],dtype=float)
    hit = np.asarray([b['detected80'] for b in valid],dtype=bool)
    check(np.array_equal(hit,cov>=.80) and abs(100.*hit.mean()-recorded)<1e-5,
          'BDR80 与原评分不一致，请核对评分器版本')
    return cov,hit,valid


def bound(tp, denom, recovered, removed):
    return 200.*(tp+recovered)/(denom+recovered-removed)


def analyse(y, v, u, common, old_v, xyz, v_cov, v_hit, u_hit):
    # common 表示 V(旧) 与全部 20 份旧掩膜一致，不读取真值。
    # v 是本臂同卡的 V。仅在发生改变的坐标计算各区域的精确贡献。
    sel = np.flatnonzero(v!=u)
    t, pred = y.ravel()[sel], u.ravel()[sel]
    c = common.ravel()[sel]
    device = old_v.ravel()[sel]!=v.ravel()[sel]
    parts = dict(common=c & ~device, disputed=~c & ~device, replay_diff=device)
    tp, den = n(y & v), n(y)+n(v)
    end_den = n(y)+n(u)
    d = 2.*tp/den
    a,b,r,e = (t & pred, ~t & pred, ~t & ~pred, t & ~pred)
    row = {}
    for name, take in parts.items():
        A,B,R,E = [int(n(vec & take)) for vec in (a,b,r,e)]
        row[name+'_pp'] = 100.*((2.-d)*(A-E)-d*(B-R))/end_den
        for key,value in zip(('fix_fn','new_fp','fix_fp','new_fn'),(A,B,R,E)):
            row[name+'_'+key] = value
    check(abs(sum(row[s+'_pp'] for s in parts)-(score(y,u)-100*d))<1e-7, '区域分解不闭合')
    # 真值中心线上原来正确、现在被删的体素。一个点只恢复一次。
    hit = y[xyz] & v[xyz] & ~u[xyz]
    k = len(np.unique(np.ravel_multi_index(tuple(ax[hit] for ax in xyz), y.shape)))
    lost, gain = v_hit & ~u_hit, ~v_hit & u_hit
    row.update(branch_n=len(lost),lost80=int(n(lost)),gained80=int(n(gain)),
               lost_from_80_90=int(n(lost & (v_cov < .9))),
               lost_from_90_100=int(n(lost & (v_cov >= .9))),
               restore_center_dice=200.*(n(y & u)+k)/(end_den+k),
               restore_all_deleted_tp_dice=200.*(n(y & u)+n(e))/(end_den+n(e)),
               best_add_dice=bound(tp,den,n(a),0),
               best_delete_dice=bound(tp,den,0,n(r)),
               best_pair_dice=bound(tp,den,n(a),n(r)))
    check(row['best_pair_dice']+1.e-8 >= max(score(y,u),100*d,row['restore_all_deleted_tp_dice']),
          '二选一理论上限异常')
    return row


def paths(args):
    old = args.old.resolve()
    baseline = next((old/a for a in ('G1','F2plus')
                     if (old/a/'val_00000.csv').is_file() and
                     (old/a/'validation_00000'/'masks').is_dir()),None)
    check(baseline is not None,'缺少旧 V90k 掩膜及评分')
    ref = (baseline,0,load_csv(baseline,0,False))
    oldpool = [(old/a,k,load_csv(old/a,k,False)) for a in ('F2plus','G1','G1D')
               for k in (STEPS+EXTRA if a=='F2plus' else STEPS)]
    arms = {}
    for arm in ('H1','H2','H3','I1'):
        root = getattr(args,arm.lower())
        if root is None:
            continue
        root = root.resolve()
        if not (root/'val_00000.csv').is_file() and (root/arm).is_dir():
            root = root/arm
        checks = [k for k in STEPS if (root/('val_%05d.csv'%k)).is_file()]
        if not checks:
            print(arm, '没有正式验证，跳过')
            continue
        arms[arm] = [(root,k,load_csv(root,k)) for k in [0]+checks]
    check(arms,'找不到完整的 H 轮次。请检查路径')
    return ref,oldpool,arms


def run(args):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    src, code = args.src.resolve(),args.h1_code.resolve()
    sys.path[:0]=[str(src),str(code)]
    def local(name, folder):
        mod=importlib.import_module(name)
        check(Path(mod.__file__).resolve()==folder/(name+'.py'), '本地模块路径不匹配 '+name)
        return mod
    project=local('val_v2',src)
    site=local('site_local',code)
    audit=local('PARSE2022_ZeroTrain_Audit',code)
    cases = list(project.SPLIT['val'])
    check(len(cases)==len(set(cases))==16 and cases==list(project.VAL)==list(site.VAL)
          and not (set(cases)&(set(project.SPLIT['train'])|set(project.SPLIT['test'])))
          and all(Path(k).name==k and k not in ('','.','..') for k in cases),'只准使用原 val16')
    check(Path(project.LABELS).resolve()==Path(site.LABELS).resolve(),'标签目录与评分器不一致')
    ref,oldpool,arms=paths(args)
    details, pools, flips = [],[],[]
    for code_id,case in zip(CODES,cases):
        print('读取',code_id,flush=True)
        y,grid = audit.readmask(Path(project.LABELS)/(case+'.nii.gz'))
        check(y.any(),'真值为空')
        spacing = np.asarray(grid[3][::-1],dtype=float)
        def read(rec):
            path,step,table = rec
            pred,_ = audit.readmask(mask_path(path,step,case),grid)
            check(pred.any() and abs(score(y,pred)-table[code_id]['dice'])<1e-5,
                  '掩膜与评分不一致 '+code_id+' '+path.name+' '+str(step))
            return pred
        old_v = read(ref)
        common = np.ones(y.shape,dtype=bool)
        for rec in oldpool:
            common &= read(rec)==old_v
        errors = np.flatnonzero(old_v!=y)
        missed = y.ravel()[errors]
        tp,den = n(y & old_v), n(y)+n(old_v)
        fixed = ~common.ravel()[errors]
        def ceiling(vec):
            return bound(tp,den,n(vec & missed),n(vec & ~missed))
        prev = ceiling(fixed)
        graph = site._reference(case,y,spacing)
        xyz = tuple(np.asarray(graph['coords_zyx'],dtype=np.int64).T)
        for arm,entries in arms.items():
            v = read(entries[0])
            vr = entries[0][2][code_id]
            vc,vh,vb = rate(site,graph,v,vr['bdr80'])
            vg,vp = directions(site,y,v,spacing)
            check(abs(max(vg,vp)-vr['hd95'])<1e-5, 'V 的 HD95 不闭合')
            for rec in entries[1:]:
                u = read(rec)
                step,ur = rec[1],rec[2][code_id]
                uc,uh,ub = rate(site,graph,u,ur['bdr80'])
                check([b['branch_id'] for b in vb]==[b['branch_id'] for b in ub], '分支次序不一致')
                for j in np.flatnonzero(uh!=vh):
                    flips.append(dict(arm=arm,step=step,case=code_id,branch_id=vb[j]['branch_id'],
                                length_mm=vb[j]['length_mm'],v_coverage=vc[j],h_coverage=uc[j],
                                change='gained' if uh[j] else 'lost'))
                ug,up = directions(site,y,u,spacing)
                check(abs(max(ug,up)-ur['hd95'])<1e-5,'候选 HD95 不闭合')
                row = dict(arm=arm,step=step,case=code_id,v_dice=vr['dice'],dice=ur['dice'],
                        delta_dice_pp=ur['dice']-vr['dice'],delta_bdr80_pp=ur['bdr80']-vr['bdr80'],
                        delta_hd95_mm=ur['hd95']-vr['hd95'],delta_gt_to_pred_mm=ug-vg,
                        delta_pred_to_gt_mm=up-vp)
                row.update(analyse(y,v,u,common,old_v,xyz,vc,vh,uh))
                details.append(row)
                fixed |= u.ravel()[errors]==missed
                del u
            del v
        pools.append(dict(case=code_id,old20_with_v=prev,old20_with_v_and_all_candidates=ceiling(fixed)))
        del old_v,common,y
    check(abs(mean(r['old20_with_v'] for r in pools)-88.25978)<.001,
          '未复现旧20份预测的 88.25978%，请核对旧目录及标签')
    return details,pools,flips


def output(out,rows,pools,flips):
    def write(name,data):
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    out.mkdir(parents=True,exist_ok=False)
    write('patients.csv',rows)
    write('pool_oracles.csv',pools)
    if flips:
        write('branch_flips.csv',flips)
    lines=['# 验证集纠错诊断','','只读分析。以下真值辅助的数值不得用于推理、选模或独立测试。所有均值为患者等权，变化相对本臂同卡 V90k。','',
           '旧 V 与 20 份旧预测逐体素理想 Dice 为 %.5f%%。再加入本次列出的全部轮次后为 %.5f%%，未限制 BDR80、HD95。' %
             tuple(mean(r[k] for r in pools) for k in ('old20_with_v','old20_with_v_and_all_candidates')),
           '','|方案|步数|ΔDice (pp)|旧一致区贡献|旧分歧区贡献|基线复测差异区贡献|ΔBDR80 (pp)|ΔHD95 (mm)|失去 / 新得分支总数|仅恢复误删真中心点 Dice (%)|恢复全部误删 TP 的 Dice (%)|V 与本轮逐体素理想 Dice (%)|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    summary=[]
    for (arm,step),group in itertools.groupby(sorted(rows,key=lambda r:(r['arm'],r['step'])),key=lambda r:(r['arm'],r['step'])):
        g=list(group)
        check(len(g)==16,'整例数不足')
        m={k:mean(r[k] for r in g) for k in g[0] if k not in ('arm','case','step')}
        summary.append(dict(arm=arm,step=step,**m))
        lines.append('|%s|%d|%+.5f|%+.5f|%+.5f|%+.5f|%+.5f|%+.5f|%d / %d|%.5f|%.5f|%.5f|' %
                     (arm,step,m['delta_dice_pp'],m['common_pp'],m['disputed_pp'],m['replay_diff_pp'],
                      m['delta_bdr80_pp'],m['delta_hd95_mm'],sum(r['lost80'] for r in g),
                      sum(r['gained80'] for r in g),m['restore_center_dice'],m['restore_all_deleted_tp_dice'],m['best_pair_dice']))
    lines+=['','## 如何判断下一步','',
            '- 三项区域贡献之和等于本轮 ΔDice。旧一致指旧 V 与全部旧掩膜同类，既包括共同错也包括共同对。共同区净贡献为正才说明修对的收益超过新破坏的代价。新旧 V 不同的体素单列。',
            '- 最右三列均借助真值。仅恢复真中心点、恢复所有误删正体素均保留原错误新增。若恢复全部误删仍不达标，单靠阻止误删不够。二选一理想值只约束从这一对硬掩膜中择取标签的方案。',
            '- patients.csv 的 best_add_dice 和 best_delete_dice 分别只保留正确的新增、正确的删除，均相对 V 构造。它们与上限均未限制另两个指标。',
            '- 有分支跨线时，branch_flips.csv 列出病例代号、参考分支编号、长度及变化。查看 lost_from_80_90 与 lost_from_90_100，有效分支按 V 的原始整支覆盖分组。总数只做病因分析，正式 BDR80 逐患者等权。双向 HD95 差用于判断是哪一侧变差，正式 HD95 先在每例取两方向最大值再配对。',
            '- means.csv 的分支数与体素数是每例均值，表中失去和新得的分支为 16 例总数。只有五个正式轮次齐全才能按原方案选模。不要按诊断列挑模型。']
    write('means.csv',summary)
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)
    print(out.resolve())


def selftest():
    xyz = (np.zeros(6,dtype=int),np.zeros(6,dtype=int),np.arange(6))
    class Example:
        @staticmethod
        def branch_coverages(graph,pred):
            c = (pred[xyz] @ np.array([.5,1,1,1,1,.5]))/5.
            return {},[dict(coverage=c,detected80=c>=.8,exclusion_reason='')]
    x=np.ones((1,1,6),bool)
    x[:,:,2]=False
    check(rate(Example,None,x,100)[1][0], '等于 80% 应保留')
    rng=np.random.default_rng(2026)
    for _ in range(100):
        y,v,u,common,old=[rng.random((2,3,8))<.5 for _ in range(5)]
        vc = np.array([v[xyz].mean()])
        row=analyse(y,v,u,common,old,xyz,vc,vc>=.8,np.array([u[xyz].mean()>=.8]))
        center=np.zeros_like(y)
        center[xyz]=True
        for k,p in [('best_add_dice',v|(y&u)),('best_delete_dice',v&(y|u)),
                    ('restore_all_deleted_tp_dice',u|(v&y)),('restore_center_dice',u|(v&y&center)),
                    ('best_pair_dice',np.where(v!=u,y,v))]:
            check(abs(row[k]-score(y,p))<1e-8,k)
    print('PASS: 100 synthetic paired decompositions, 500 counterfactuals and 80% threshold')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('src','h1-code','old','h1','h2','h3','i1','out'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        selftest()
        return
    if not all((args.src,args.h1_code,args.old,args.h1)):
        p.error('需给出 --src --h1-code --old --h1')
    out=args.out or Path('H_audit_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    check(not out.exists(),'输出目录已存在，请另选目录')
    output(out,*run(args))


if __name__=='__main__':
    main()
