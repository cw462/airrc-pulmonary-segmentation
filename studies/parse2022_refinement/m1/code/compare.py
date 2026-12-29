"""Compare one completed M1 against a completed original J v1/J3 Vmatch.
Only reads coded validation scores, identities and timings. No checkpoints or masks.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from lrun import report
from lrun.common import atomic, digest, read, schedule, signature, table, write


# Frozen hashes from the original J worker, using the worker manifest convention.
LEGACY = {'__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'common.py': '80b49c5a2cf78ff04a903e0c107e00ae30ce893a9c5d62edb039f8b5d1914506',
 'data.py': 'c016427a75cb281e2c381654812500ea9b4dc556d26ae27f2e5647632f41e188',
 'edit.py': '3bd6966de21af32b738f90da74dc2fa6cd0462cdb2566694ed2315c4e5689956',
 'loss.py': '89fd93fb10c1b07856e25ee4b224ee9c8a4cc85ff32c585f08ee1699ea496ebe',
 'metrics.py': 'adc7620196bb3deecefe54f161a012b1d98753421abe9a1200e59fafe84580c1',
 'model.py': '09f3c63f08659dd3cfb8c39c58c45f58eb4e33320fe85802a042bc4a95bf0026',
 'project.py': 'c152223fa5ff6e4b8e54242a87da5e571ee003608e9072340d73554ecc553259',
 'regions.py': '8fdc1300e310d382ab7604ef6bea0ee05b1c6c72988b0fe348c2c08f281fa087',
 'toy_ves.py': '83760f15a644f0229f3e54f77f942f5e3ab1375e815d0fb9770345f6849347b1',
 'tube.py': '2b6198c8947f44b2a857c70cefed1591b6599060ae45803f25cbe4e403ea3114',
 'worker.py': '6e090ac21a604c94c4359260ef7fe4e4deb714a344456a2c445e7a2e1ec323b4'}


# Original PARSE2022 J3 Vmatch worker, same digest convention.
J3 = {'__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'backbone.py': '5d34b3b0df072d0b2872c4bd634b87f76a21eb792bbce3677d3c9f955e7779af',
 'common.py': '80b49c5a2cf78ff04a903e0c107e00ae30ce893a9c5d62edb039f8b5d1914506',
 'data.py': '8ff771d2906ac8422c663a6ae12973d8d2ee94ab2db0c469781fcd6e5207bc6a',
 'loss.py': 'ef750e184f0b026a05db632768eddf4e646c9c4967961d29fb356b671e99270d',
 'metrics.py': 'adc7620196bb3deecefe54f161a012b1d98753421abe9a1200e59fafe84580c1',
 'model.py': 'f7ba224972dd65888e7bfdf442eff3a4fff00d60515774859025fb5f2f9cc722',
 'project.py': 'c152223fa5ff6e4b8e54242a87da5e571ee003608e9072340d73554ecc553259',
 'regions.py': '8fdc1300e310d382ab7604ef6bea0ee05b1c6c72988b0fe348c2c08f281fa087',
 'toy_ves.py': '83760f15a644f0229f3e54f77f942f5e3ab1375e815d0fb9770345f6849347b1',
 'worker.py': '2f00e92316b8ba24190b4519152aa41988ff74d27cb533db0bc2191a8730d892'}


def current_code():
    return {p.name:digest(p) for p in Path(report.__file__).parent.glob('*.py')
            if p.stem not in ('demo','report')}


def load(path):
    return json.loads(read(path))


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))


def require(ok,message):
    if not ok:
        raise ValueError(message)


def number(value):
    v=float(value)
    require(math.isfinite(v) and v>=0,'Malformed elapsed time or cost')
    return v


def read_arm(folder,arm,demo):
    steps=schedule(demo)
    cfg=load(folder/'config.json')
    done=load(folder/'complete.json')
    sel=load(folder/'selected.json')
    tag=signature({k:v for k,v in cfg.items() if k not in ('signature','gpu_uuid','device')})
    require(cfg['signature']==done['signature']==sel['signature']==tag, 'Run signature mismatch')
    require(sel['arm']==cfg['arm']==arm and sel['teacher_sha256']==cfg['teacher_sha256'],
            'Wrong arm or V90k weights')
    require(cfg['demo']==done['demo']==sel['demo']==demo and cfg['final']==done['final']==steps[-1],
            'Incomplete or mismatched real/synthetic mode')
    augmentation='paired_flip_gain_v1'
    require((cfg['seed'],cfg['batch'],cfg['local_mm'],cfg['step_fraction'],cfg['augmentation'])
            ==(2026,2,.8,.5,augmentation),'Different training settings')
    if arm=='M1' and cfg['code']==current_code():
        edition=arm
    elif arm=='Vmatch' and cfg['code']==LEGACY:
        edition='J_v1'
    elif arm=='Vmatch' and cfg['code']==J3:
        edition='J3'
    else:
        raise ValueError('Unrecognized worker. Check M1 or original J v1/J3 Vmatch.')
    if not demo:
        ident=load(folder/'identity.json')
        require(ident['teacher']==cfg['teacher_sha256'] and ident['cases']==16
                and ident['device']==cfg['gpu_uuid'] and ident['deterministic'] is True
                and ident['different_voxels']==0, 'Invalid same-device V90k replay')
        require(signature((cfg['gpu_uuid'],cfg['protocol_id']))==cfg['source'],
                'Protocol fingerprint mismatch')
    vals={k:report._read(folder/f'val_{k:05d}.csv',demo,legacy=(arm=='Vmatch')) for k in (0,*steps)}
    require(all(v.keys()==vals[0].keys() for v in vals.values()),'Metrics changed across rounds')
    best=max(steps,key=lambda k:report._avg(vals[k]['dice']))
    require(sel['step']==best,'Selection mismatch')
    train=rows(folder/'training.csv')
    block=1 if demo else 500
    require([int(t['step']) for t in train]==list(range(block,steps[-1]+1,block)),
            'Missing training blocks')
    caches=[load(f) for f in folder.glob('cache_timing_*.json')]
    require(demo or (caches and all(c['n']==64 for c in caches)),'Missing train64 cache timings')
    prep=sum(number(c['seconds']) for c in caches)
    offline=0.
    if arm=='M1' and not demo:
        stamp=load(folder/'teacher_cost.json')
        require(stamp['n']==64 and stamp['teacher_sha256']==cfg['teacher_sha256']
                and bool(cfg['native_source']) and cfg['native_source']==stamp['source_id'],
                'Incompatible V90k prediction cache')
        amount=stamp['seconds']
        offline=None if amount is None else number(amount)
    train_time={k:sum(number(t['seconds']) for t in train if int(t['step'])<=k) for k in steps}
    elapsed={k:(None if offline is None else offline+prep+train_time[k]) for k in steps}
    inf=[] if demo else [load(folder/f'infer_{k}.json') for k in steps]
    require(all(s['n']==16 for s in inf),'Incomplete validation timing')
    params=load(folder/'params.json')
    cost=dict(arm=arm,demo=int(demo),edition=edition,augmentation=augmentation,
        teacher_s='unknown' if offline is None else offline,cache_s=prep,train_s=train_time[steps[-1]],
        teacher_cache_train_s='' if offline is None else elapsed[steps[-1]],
        train_peak_MiB=max(number(t['peak_MiB']) for t in train),
        val_total_s=sum(number(load(folder/f'timing_{k:05d}.json')['seconds']) for k in (0,*steps)),
        val16_pipeline_s_median=np.median([number(s['seconds']) for s in inf]) if inf else '',
        val16_peak_MiB=max((number(s['peak_MiB']) for s in inf),default=''),
        trainable=int(params['trainable']),inference=int(params['inference']))
    return cfg,vals,best,cost,elapsed


def compare(arm,control,out,demo=False):
    folder,control,out=[Path(p).resolve() for p in (arm,control,out)]
    require(not any(out==p or p in out.parents for p in (folder,control)),'Keep output outside arm folders')
    name=load(folder/'config.json')['arm']
    require(name=='M1','--arm must point to a completed M1 directory')
    left,x,s,c1,t1=read_arm(folder,name,demo)
    right,y,k,c2,t2=read_arm(control,'Vmatch',demo)
    for key in ('device','protocol_id','teacher_sha256','seed','batch','local_mm','step_fraction','final'):
        require(left[key]==right[key],f'Protocol mismatch: {key}')
    # The older evaluator only logged the maximum of the two P95 values.
    # Never impute either direction from this maximum. Compare every shared field.
    common=[m for m in report.METRICS if m in x[0] and m in y[0]]
    require(set(x[0]).symmetric_difference(y[0]).issubset(report.P95)
            and all(np.array_equal(x[0][m],y[0][m]) for m in common),
            'V90k patient replay differs across devices')
    steps=schedule(demo)
    diagnostics={}
    if not demo:
        regions,branches,actions=report._diagnostics(folder,x,steps)
        diagnostics={'regions':regions,'branch_summary':branches,'action_summary':actions}
    budget=None if t1[steps[-1]] is None else min(t1[steps[-1]],t2[steps[-1]])
    def last(times):
        # Use only predeclared evaluations, never interpolate from unscored checkpoints.
        if budget is None:
            return 0
        return max((t for t in steps if times[t]<=budget),default=0)
    u,v=last(t1),last(t2)
    for cost,t,h in ((c1,t1,u),(c2,t2,v)):
        cost.update(cap_s='' if budget is None else budget,last_under_cap=h,used_s=t[h] if h else '',
                    unused_s=budget-t[h] if h else '')
    draws=np.random.default_rng(2026).integers(0,16,size=(10000,16))
    summary=[]
    cases=[]
    def contrast(candidate,ref,kind,sa,sb,a,b):
        shared={m:value for m,value in b.items() if m in a}
        score,details=report._pairs(sa,shared,a,draws,candidate)
        for src,dst in ((score.values(),summary),(details,cases)):
            for row in src:
                values={('control_'+m[2:] if m.startswith('v_') else m):val for m,val in row.items()}
                dst.append(dict(demo=int(demo),contrast=kind,control=ref,control_step=sb,**values))
        return score

    panels=[]
    for t in steps:
        contrast(name,'V90k','fixed',t,0,x[t],x[0])
        contrast('Vmatch','V90k','fixed',t,0,y[t],y[0])
        fixed=contrast(name,'Vmatch','fixed',t,t,x[t],y[t])
    base=contrast(name,'V90k','selected',s,0,x[s],x[0])
    own=contrast(name,'Vmatch','own_best',s,k,x[s],y[k])
    same=contrast(name,'Vmatch','same_step',s,s,x[s],y[s])
    panels.extend([('V90k',s,0,base),('Vmatch 各自选中轮',s,k,own),
                   ('Vmatch 同步数',s,s,same),('Vmatch 固定终点',steps[-1],steps[-1],fixed)])
    if u and v:
        timed=contrast(name,'Vmatch','time_cap',u,v,x[u],y[v])
        panels.append(('Vmatch 同一时间上限',u,v,timed))
    d=base['dice']
    passed=d['delta']>0 and base['bdr80']['delta']>=0 and base['hd95']['delta']<=0
    target=passed and d['mean']>88
    advance=(passed and own['dice']['delta']>0 and same['dice']['delta']>0
             and d['improved']>=9 and d['min_loo_delta']>0)
    screen=dict(arm=name,step=s,control_best=k,demo=int(demo),dice=d['mean'],d_dice_v=d['delta'],
           d_bdr80_v=base['bdr80']['delta'],d_hd95_v=base['hd95']['delta'],
           wins_v=d['improved'],min_loo_v=d['min_loo_delta'],d_dice_ctrl_best=own['dice']['delta'],
           d_dice_ctrl_same=same['dice']['delta'],point_target=int(target),
           action='synthetic' if demo else ('stop' if not advance else 'confirm' if target else 'progress'))
    out.mkdir(parents=True,exist_ok=True)
    require(not any(out.iterdir()),'Use a new, empty comparison folder')
    for filename,items in [('screen',[screen]),('paired',summary),('patients',cases),('cost',[c1,c2])]:
        table(out/(filename+'.csv'),items)
    for filename,items in diagnostics.items():
        table(out/(filename+'.csv'),items)
    write(out/'protocol.json',dict(demo=demo,selected={name:s,'Vmatch':k},seed=2026,
        protocol_id=left['protocol_id'],teacher_sha256=left['teacher_sha256'],
        signatures={name:left['signature'],'Vmatch':right['signature']},
        control_code=c2['edition'],sampling_matched=False,crop_sampling_matched=True,
        shared_metrics=common,
        extra_sparse_point_sampling=True,train_plus_cache_cap_s=budget,
        last_under_cap={name:u,'Vmatch':v},times={name:t1,'Vmatch':t2},time_cap_evaluable=bool(u and v),
        note='SYNTHETIC ONLY' if demo else 'Exploratory val16. Intervals unadjusted for model selection.'))
    with atomic(out/'COMPARE.md') as f:
        f.write(markdown(screen,panels,[c1,c2],budget))
    archive='SYNTHETIC_ONLY.zip' if demo else f'PARSE2022_{name}_val16.zip'
    with atomic(out/archive,binary=True) as f:
        with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for key in ('COMPARE.md','screen.csv','paired.csv','patients.csv','cost.csv','protocol.json',
                        *(name+'.csv' for name in diagnostics)):
                z.write(out/key,key)
    print('SYNTHETIC ONLY' if demo else 'Development val16 only',out/archive,screen['action'])
    return screen


def markdown(screen,panels,costs,budget):
    arm=screen['arm']
    title='合成演练，禁止作为实验成绩' if screen['demo'] else f'{arm} 与 Vmatch 的验证集比较'
    lines=['# '+title,'',f'{arm} 选中第 {screen["step"]} 步，平均 Dice 为 {screen["dice"]:.6f}%。'
           '两组各自在全部预定轮次中按未舍入平均 Dice 选最高轮，并列取较早轮。','',
           '| 对照 | 候选步数 | 对照步数 | ΔDice (pp) | ΔBDR80 (pp) | ΔHD95 (mm) | Dice 胜 / 平 / 负 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for label,a,b,score in panels:
        d=score['dice']
        entries=[f'{r["delta"]:+.5f} [{r["lo95"]:+.5f}, {r["hi95"]:+.5f}]'
                 for r in (score[k] for k in report.CORE)]
        lines.append(f'| {label} | {a} | {b} | ' + ' | '.join(entries) +
                     f' | {d["improved"]} / {d["tied"]} / {d["declined"]} |')
    lines.extend(['','差值均为候选减对照。HD95 越低越好。按 16 例同病例差有放回重采样 10,000 次，'
                  '方括号为 95% 百分位区间，未校正选模、多指标或多方法比较。'
                  '区间含零时该项差异未确立。单种子结果不能证明跨种子稳定性。',''])
    if not screen['demo']:
        status={'confirm':'达到开发目标并通过一致性筛查，建议锁定后独立确认。',
                'stop':'未通过全部筛查条件，停止当前配置。',
                'progress':'通过一致性筛查，Dice 尚未超过 88%。'}
        lines.extend(['**'+status[screen['action']]+'**','',
                     '开发目标为选中轮 Dice 严格超过 88% 且高于 V90k，BDR80 不下降，HD95 不增加。'
                     '一致性筛查要求三个指标相对 V90k 满足上述方向，至少 9 例 Dice 提高，任去一例后平均增益仍为正，'
                     '并且平均 Dice 高于 Vmatch 的同一步与其各自选中轮。筛查仅依据点估计。',''])
    lines.extend(['## 资源开销','',
                 '| 组别 | 离线 V 推理 (s) | 训练缓存 (s) | 训练 (s) | 整例验证总计 (s) | 16 例推理中位耗时 (s) |',
                 '|---|---:|---:|---:|---:|---:|'])
    for c in costs:
        values=[f'{v:.2f}' if isinstance(v,(float,int)) else '未知' for v in
                (c[k] for k in ('teacher_s','cache_s','train_s','val_total_s','val16_pipeline_s_median'))]
        lines.append(f'| {c["arm"]} | '+' | '.join(values)+' |')
    lines+=['','同样的更新次数不能保证计算量或总耗时相同。时间上限取两组离线 V 推理、训练缓存和训练累计耗时的较小值。'
               '在此上限内分别取最后一次预设验证，验证本身耗时另列。硬件负载、重启与离散轮次会影响计时。']
    lines+=['','M1 与 Vmatch 使用相同的裁块和增强方案。M1 额外构建整例图、抽取稀疏点并执行纠错。整体差异无法单独归因于网络结构。'
                '旧 Vmatch 若缺双向 P95，仅对两组共同记录的指标做配对，不用 HD95 反推方向分量。']
    if budget is None:
        lines+=['','离线 V 推理耗时未知，跳过时间上限比较。']
    elif not all(c['last_under_cap'] for c in costs):
        lines+=['','至少一组在时间上限前没有完整验证，跳过该项比较。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('--arm','--control','--out'):
        p.add_argument(key,required=True,type=Path)
    p.add_argument('--demo',action='store_true')
    args=p.parse_args()
    compare(args.arm,args.control,args.out,args.demo)
