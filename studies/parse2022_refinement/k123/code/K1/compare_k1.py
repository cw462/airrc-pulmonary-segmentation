"""Compare formal K1 to original Vmatch (J v1 or J3). Development validation only.
Only reads coded validation scores, identities and timings. No checkpoints or masks.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from krun import report
from krun.common import atomic, digest, read, schedule, signature, table, write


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


# Frozen Vmatch worker from the original J3 worker.
J3_CONTROL = {'__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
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


def read_arm(folder,arm):
    demo=False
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
    require((cfg['seed'],cfg['batch'],cfg['local_mm'],cfg['step_fraction'],cfg['augmentation'])
            ==(2026,2,.8,.5,'paired_flip_gain_v1'),'Different training settings')
    if arm=="K1" and cfg["code"]==current_code():
        edition="K1"
        require(bool(cfg.get("cache_id")), "Missing training cache identity")
    elif arm=="Vmatch" and cfg["code"]==LEGACY:
        edition="J_v1"
    elif arm=="Vmatch" and cfg["code"]==J3_CONTROL:
        edition="J3"
    else:
        raise ValueError("Unrecognized worker. Use the run's exact K1 sources and frozen Vmatch from J v1 or J3.")
    ident=load(folder/"identity.json")
    require(ident["teacher"]==cfg["teacher_sha256"] and ident["cases"]==16
            and ident["device"]==cfg["gpu_uuid"] and ident["deterministic"] is True
            and ident["different_voxels"]==0, "Invalid same-device V90k replay")
    require(signature((cfg["gpu_uuid"],cfg["protocol_id"]))==cfg["source"],
            "Protocol fingerprint mismatch")
    vals={k:report._read(folder/f'val_{k:05d}.csv',demo) for k in (0,*steps)}
    require(all(v.keys()==vals[0].keys() for v in vals.values()),'Metrics changed across rounds')
    best=max(steps,key=lambda k:report._avg(vals[k]['dice']))
    require(sel['step']==best,'Selection mismatch')
    train=rows(folder/'training.csv')
    block=500
    require([int(t['step']) for t in train]==list(range(block,steps[-1]+1,block)),
            'Missing training blocks')
    caches=[load(f) for f in folder.glob('cache_timing_*.json')]
    require(caches and all(c['n']==64 for c in caches),'Missing train64 cache timings')
    prep=sum(number(c['seconds']) for c in caches)
    train_only={k:sum(number(t["seconds"]) for t in train if int(t["step"])<=k) for k in steps}
    inf=[load(folder/f"infer_{k}.json") for k in steps]
    require(all(s["n"]==16 for s in inf),"Incomplete validation timing")
    params=load(folder/"params.json")
    teacher_s=0.
    if arm=="K1":
        path=folder/"teacher_cost.json"
        value=load(path)["seconds"] if path.is_file() else None
        teacher_s=None if value is None else number(value)
    # No imputation when teacher generation was not timed. Even for a shared
    # cache we charge the full generation duration if the value is known.
    elapsed=None if teacher_s is None else {
        k:train_only[k]+prep+teacher_s for k in steps}
    cost=dict(arm=arm,demo=0,edition=edition,cache_s=prep,
        teacher_generation_s=teacher_s if teacher_s is not None else "",
        teacher_cost_known=int(teacher_s is not None),train_s=train_only[steps[-1]],
        train_peak_MiB=max(number(t["peak_MiB"]) for t in train),
        val_total_s=sum(number(load(folder/f"timing_{k:05d}.json")["seconds"]) for k in (0,*steps)),
        val16_pipeline_s_median=np.median([number(s["seconds"]) for s in inf]),
        val16_peak_MiB=max(number(s["peak_MiB"]) for s in inf),
        trainable=int(params["trainable"]),inference=int(params["inference"]))
    return cfg,vals,best,cost,elapsed


def compare(k1,control,out):
    k1,control,out=map(lambda path:Path(path).resolve(),(k1,control,out))
    require(not any(out==p or p in out.parents for p in (k1,control)),"Keep output outside arm folders")
    left,x,s,c1,t1=read_arm(k1,"K1")
    right,y,k,c2,t2=read_arm(control,"Vmatch")
    for key in ("device","protocol_id","teacher_sha256","seed","batch","local_mm",
                "step_fraction","augmentation","final"):
        require(left[key]==right[key],f"Protocol mismatch: {key}")
    require(x[0].keys()==y[0].keys() and all(np.array_equal(a,y[0][m]) for m,a in x[0].items()),
            "V90k patient replay differs across devices")
    steps=schedule(False)
    budget=None if t1 is None else min(t1[steps[-1]],t2[steps[-1]])

    def last(times):
        if budget is None:
            return 0
        return max((t for t in steps if times[t]<=budget),default=0)

    u,v=last(t1),last(t2)
    for cost,t,h in ((c1,t1,u),(c2,t2,v)):
        cost.update(cap_s=budget if budget is not None else "",last_under_cap=h if h else "",
                    used_s=t[h] if h else "",unused_s=budget-t[h] if h else "")
    draws=np.random.default_rng(2026).integers(0,16,size=(10000,16))
    summary=[]; cases=[]

    def contrast(arm,ref,kind,sa,sb,a,b):
        score,details=report._pairs(sa,b,a,draws,arm=arm)
        for src,dst in ((score.values(),summary),(details,cases)):
            for row in src:
                values={('control_'+m[2:] if m.startswith('v_') else m):val for m,val in row.items()}
                dst.append(dict(demo=0,contrast=kind,control=ref,control_step=sb,**values))
        return score

    for t in steps:
        contrast('K1','V90k','fixed',t,0,x[t],x[0])
        contrast('Vmatch','V90k','fixed',t,0,y[t],y[0])
        contrast('K1','Vmatch','fixed',t,t,x[t],y[t])
    base=contrast('K1','V90k','selected',s,0,x[s],x[0])
    own=contrast('K1','Vmatch','own_best',s,k,x[s],y[k])
    same=contrast('K1','Vmatch','same_step',s,s,x[s],y[s])
    if u and v:
        contrast('K1','Vmatch','time_cap',u,v,x[u],y[v])
    d=base['dice']
    passed=d['delta']>0 and base['bdr80']['delta']>=0 and base['hd95']['delta']<=0
    target=passed and d['mean']>88
    advance=(passed and own['dice']['delta']>0 and same['dice']['delta']>0
             and d['improved']>=9 and d['min_loo_delta']>0)
    screen=dict(arm='K1',step=s,control_best=k,demo=0,dice=d['mean'],d_dice_v=d['delta'],
           d_bdr80_v=base['bdr80']['delta'],d_hd95_v=base['hd95']['delta'],
           wins_v=d['improved'],min_loo_v=d['min_loo_delta'],d_dice_ctrl_best=own['dice']['delta'],
           d_dice_ctrl_same=same['dice']['delta'],point_target=int(target),
           action=('stop' if not advance else 'confirm' if target else 'ablate'))
    out.mkdir(parents=True,exist_ok=True)
    require(not any(out.iterdir()),'Use a new, empty comparison folder')
    for name,items in [('screen',[screen]),('paired',summary),('patients',cases),('cost',[c1,c2])]:
        table(out/(name+'.csv'),items)
    write(out/'protocol.json',dict(demo=False,selected=dict(K1=s,Vmatch=k),seed=2026,
        protocol_id=left['protocol_id'],teacher_sha256=left['teacher_sha256'],
        signatures=dict(K1=left['signature'],Vmatch=right['signature']),
        control_code=c2['edition'],train_plus_cache_cap_s=budget,last_under_cap=dict(K1=u,Vmatch=v),
        times=dict(K1=t1,Vmatch=t2),time_cap_evaluable=bool(u and v),
        note=("仅限开发验证。按患者配对，百分指标差值用百分点。区间未校正多轮选模。"
              "相同步数不能隔离额外教师监督和训练开销。时间上限仅涵盖本轮训练、缓存与教师推理，"
              "不含已完成的 H3/J3 训练、验证和调度等待。不同机器负载会影响墙钟时间。"
              "若生成缓存耗时未知，不输出时间上限对照。时间上限内选各自最后一个完整检查点。")))
    name='PARSE2022_K1_val16.zip'
    with atomic(out/name,binary=True) as f:
        with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
            # Fixed allowlist, rebuilt numeric tables only. Never copy configs or local reports.
            for key in ('screen.csv','paired.csv','patients.csv','cost.csv','protocol.json'):
                z.write(out/key,key)
    print('Development val16 only',out/name,screen['action'])
    return screen


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('--k1','--control','--out'):
        p.add_argument(key,required=True,type=Path)
    args=p.parse_args()
    compare(args.k1,args.control,args.out)
