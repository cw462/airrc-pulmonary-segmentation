"""Validation-only paired contrasts. Requires Vmatch, never reads holdout labels."""
import argparse,csv,json,zipfile
from pathlib import Path
import numpy as np
from jrun import report
from jrun.common import atomic,table,read,schedule,write
from jrun.model import ARMS

def load(f):
    return json.loads(read(f))
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as h: return list(csv.DictReader(h))

def compare(root,arms,demo=False):
    if 'Vmatch' in arms or len(set(arms))!=len(arms): raise ValueError("List unique candidates only")
    all_arms=['Vmatch',*arms]
    steps=schedule(demo)
    reference=None
    data,chosen,cost,elapsed,configs={},{},[],{},{}
    for a in all_arms:
        loc=root/a
        cfg=load(loc/'config.json')
        done=load(loc/'complete.json')
        if (cfg['arm']!=a or cfg['demo']!=demo or done['demo']!=demo or
            done['signature']!=cfg['signature'] or done['final']!=steps[-1]):
            raise ValueError(f'{a}: wrong mode, signature or training length')
        spec={k:cfg[k] for k in ('teacher_sha256','seed','protocol_id','batch','augmentation','code',
                                 'final','local_mm','step_fraction','device')}
        if reference is None: reference=spec
        if spec!=reference: raise ValueError('Cannot combine unmatched protocols')
        configs[a]=cfg['signature']
        data[a]={s:report._read(loc/f'val_{s:05d}.csv',demo) for s in (0,*steps)}
        if any(not np.array_equal(v,data['Vmatch'][0][k]) for k,v in data[a][0].items()):
            raise ValueError('V90k patient metrics differ across devices. Rerun on matched hardware.')
        if not demo and not list(loc.glob('cache_timing_*.json')):
            raise ValueError('Missing cache timing for '+a)
        chosen[a]=max(steps,key=lambda s:report._avg(data[a][s]['dice']))
        if chosen[a]!=int(load(loc/'selected.json')['step']): raise ValueError('Selection mismatch')
        train=rows(loc/'training.csv')
        if [int(r['step']) for r in train]!=list(range(1 if demo else 500,steps[-1]+1,1 if demo else 500)):
            raise ValueError('Incomplete timing data')
        cache=sum(load(p)['seconds'] for p in loc.glob('cache_timing_*.json'))
        elapsed[a]={s:cache+sum(float(r['seconds']) for r in train if int(r['step'])<=s) for s in steps}
        inf=[] if demo else [load(loc/f'infer_{s}.json') for s in steps]
        cost.append(dict(arm=a,demo=int(demo),cache_s=cache,train_s=elapsed[a][steps[-1]]-cache,
            val_total_s=sum(load(loc/f'timing_{s:05d}.json')['seconds'] for s in (0,*steps)),
            train_peak_MiB=max(float(r['peak_MiB']) for r in train),
            val16_pipeline_s_median=np.median([r['seconds'] for r in inf]) if inf else '',
            val16_peak_MiB=max((r['peak_MiB'] for r in inf),default=''),**load(loc/'params.json')))
    budget=min(v[steps[-1]] for v in elapsed.values())
    capped={a:max((s for s in steps if elapsed[a][s]<=budget),default=0) for a in all_arms}
    draws=np.random.default_rng(2026).integers(0,16,size=(10000,16))
    scores=[];cases=[];decisions=[]
    for a in arms:
        report.ARM=a
        contrasts=[('fixed',s,s) for s in steps]+[('own_best',chosen[a],chosen['Vmatch'])]
        if capped[a] and capped['Vmatch']: contrasts.append(('time_cap',capped[a],capped['Vmatch']))
        for kind,sa,sb in contrasts:
            pairs,details=report._pairs(sa,data['Vmatch'][sb],data[a][sa],draws)
            for src,dst in [(pairs.values(),scores),(details,cases)]:
                for r in src:
                    rec={('control_'+k[2:] if k.startswith('v_') else k):v for k,v in r.items()}
                    dst.append(dict(demo=int(demo),contrast=kind,control='Vmatch',control_step=sb,**rec))
        s=chosen[a]
        vs,_=report._pairs(s,data[a][0],data[a][s],draws)
        sel,_=report._pairs(s,data['Vmatch'][chosen['Vmatch']],data[a][s],draws)
        same,_=report._pairs(s,data['Vmatch'][s],data[a][s],draws)
        pass_v=vs['dice']['delta']>0 and vs['bdr80']['delta']>=0 and vs['hd95']['delta']<=0
        gain=sel['dice']['delta']>0 and same['dice']['delta']>0
        target=pass_v and vs['dice']['mean']>88.
        go=pass_v and gain and vs['dice']['improved']>=9 and vs['dice']['min_loo_delta']>0
        decisions.append(dict(arm=a,demo=int(demo),step=s,control_best=chosen['Vmatch'],dice=vs['dice']['mean'],
            d_dice_v=vs['dice']['delta'],d_bdr80_v=vs['bdr80']['delta'],d_hd95_v=vs['hd95']['delta'],
            wins_v=vs['dice']['improved'],min_loo_v=vs['dice']['min_loo_delta'],
            d_dice_ctrl_best=sel['dice']['delta'],d_dice_ctrl_same=same['dice']['delta'],
            point_target=int(target),action='synthetic' if demo else ('confirm' if go and target else
                         'ablate' if go else 'stop')))
    out=root/('synthetic_comparison' if demo else 'comparison')
    out.mkdir(exist_ok=True)
    for file,records in [('cost',cost),('paired_vs_Vmatch',scores),('patients_vs_Vmatch',cases),
                         ('screen',decisions)]: table(out/(file+'.csv'),records)
    write(out/'protocol.json',dict(demo=demo,signatures=configs,selected=chosen,
            train_plus_cache_cap_s=budget,last_under_cap=capped,times=elapsed))
    if not demo:
        bundle=root/'PARSE2022_J_val16.zip'
        with atomic(bundle,binary=True) as handle:
            with zipfile.ZipFile(handle,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for name in ['screen.csv','paired_vs_Vmatch.csv','patients_vs_Vmatch.csv','cost.csv','protocol.json']:
                    z.write(out/name,'comparison/'+name)
                for a in all_arms:
                    for name in ['training.csv','params.json']:
                        z.write(root/a/name,a+'/'+name)
                    for name in ['REPORT.md','selection.csv','paired.csv','case_deltas.csv','validation.csv',
                                 'direction_groups.csv','regions.csv','branch_summary.csv']:
                        z.write(root/a/'report'/name,a+'/report/'+name)
                    for k in steps:
                        for kind in ('edit_regions','branch_flips'):
                            name=f'{kind}_{k:05d}.csv'
                            z.write(root/a/name,a+'/'+name)
        print('Local metrics bundle only:',bundle)
    print('SYNTHETIC ONLY'  if demo else 'Exploratory val16 only',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['J1','J2'])
    p.add_argument('--demo',action='store_true')
    args=p.parse_args()
    compare(args.out,args.arms,args.demo)
