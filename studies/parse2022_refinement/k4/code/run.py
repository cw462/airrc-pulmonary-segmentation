"""Four-fold selector probe, priority B/C ablations and one locked val16 model."""
import os,time,sys,traceback,json,csv,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import joblib
import numpy as np
from k4_io import root,name,image,paths,load_np,save_np
from k4_select import fold_indices,fit,predict,decide
from k4_score import score,apply
from threadpoolctl import threadpool_limits

dest=root/'results'
models=root/'models'
def log(*args):
    print(time.strftime('%F %T'),*args,flush=True)

def atomic_json(path,d):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8') as fp:json.dump(d,fp,indent=2,allow_nan=False)
    tmp.replace(path)

def table(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    tmp.replace(path)

def casefile(i,mode):
    return root/'data'/(mode+'_'+name(i)+'.npz')

def fit_file(mode,fold,indices):
    t=time.time()
    path=models/(mode+'_'+fold+'.joblib')
    if path.is_file():return
    if any(i<0 or i>=64 for i in indices):raise ValueError('Non-training case in fit')
    with threadpool_limits(limits=2):
        selected=[]
        for i in indices:
            c=load_np(casefile(i,mode))
            selected.append({k:c[k] for k in ('x','add','size','names','surface','q','branch')})
        fitted=fit(selected)
        tmp=path.with_suffix('.tmp')
        joblib.dump(fitted,tmp,compress=3)
        tmp.replace(path)
        log('FITTED',mode,fold,len(indices),'seconds',round(time.time()-t,2))

def labeldata(i):
    files=paths(i)
    v,geo=image(files['v'])
    y,_=image(files['gt'],geo)
    return y,v,np.asarray(geo[1][::-1]),geo[3]

def assess(mode,i,fold,only=None):
    t=time.time()
    part=dest/mode/(name(i)+'.json')
    if part.is_file():return
    with threadpool_limits(limits=1):
        c=load_np(casefile(i,mode))
        if i>=64 and any(k in c for k in ('q','branch','surface')):raise RuntimeError('target in val features')
        model=joblib.load(models/(mode+'_'+fold+'.joblib'))
        p=predict(model,c)
        masks,metrics=decide(c,p,2026+i,mode,controls=i<64)
        if only is not None:
            masks={only:masks[only]}
            save_np(dest/mode/(name(i)+'_decision.npz'),take=masks[only],idx=c['idx'],group=c['group'],**p)
        # Predictions are fixed before loading the label for evaluation.
        y,v,sp,dr=labeldata(i)
        rows=score(y,v,sp,dr,c,masks,full=i>=64)
        for row in rows:
            row.update(case=name(i),fold=fold)
        if i>=64:
            from k4_io import out
            with (out/'K2/val_00000.csv').open(encoding='utf-8-sig') as fp:
                ref=list(csv.DictReader(fp))[i-64]
            if ref['case']!=name(i) or any(abs(rows[0][m]-float(ref[m]))>1e-6 for m in ('dice','cldice','nsd','tsens','bdr80','hd95')):
                raise ValueError('validation baseline mismatch '+name(i))
        atomic_json(part,dict(rows=rows,diagnostic=dict(case=name(i),fold=fold,**metrics)))
        log('SCORED',mode,name(i),fold,'seconds',round(time.time()-t,1))

def parallel(fn,items,n):
    with ProcessPoolExecutor(max_workers=n,mp_context=get_context('spawn')) as pool:
        work=[pool.submit(fn,*item) for item in items]
        for f in as_completed(work):f.result()

def summarize(mode,indices,tag):
    entries=[json.loads((dest/mode/(name(i)+'.json')).read_text()) for i in indices]
    rows=[r for e in entries for r in e['rows']]
    table(dest/(tag+'_cases.csv'),rows)
    table(dest/(tag+'_decisions.csv'),[e['diagnostic'] for e in entries])
    methods=list(dict.fromkeys(r['method'] for r in rows))
    by={m:[r for r in rows if r['method']==m] for m in methods}
    ref=by['V90k']
    metrics=['dice','bdr80','hd95','hd_pred_gt','hd_gt_pred','fp_ml','fn_ml']
    if tag=='val16': metrics+=['cldice','nsd','tsens','tprec']
    pairs=[]
    values=[]
    folds=[]
    rng=np.random.default_rng(2026)
    draws=rng.integers(0,len(ref),size=(10000,len(ref)))
    def col(arm,k):
        return np.array([r[k] for r in by[arm]],float)
    for m in methods:
        records=by[m]
        if len(records)!=len(indices) or [r['case'] for r in records]!=[name(i) for i in indices]:
            raise ValueError('paired case mismatch')
        s=dict(method=m,n=len(ref))
        for k in metrics:
            x=col(m,k)
            d=x-col('V90k',k)
            s[k]=float(x.mean())
            s['delta_'+k]=float(d.mean())
            s[k+'_sd']=float(x.std(ddof=1))
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5])
            sense=1 if k in ('dice','cldice','nsd','tsens','bdr80','tprec') else -1
            pairs.append(dict(method=m,metric=k,delta=d.mean(),lo95=lo,hi95=hi,
                              improved=int((sense*d>0).sum()),tied=int((d==0).sum()),declined=int((sense*d<0).sum())))
        for k in ['fix_fn','new_fp','fix_fp','new_fn','gained','lost','actions','n_add','n_drop']:
            s[k]=int(col(m,k).sum())
        for fid in sorted(set(r['fold'] for r in ref)):
            sel=np.array([r['fold']==fid for r in records])
            frow=dict(method=m,fold=fid,n=int(sel.sum()))
            for k in ('dice','bdr80','hd95'):
                frow[k]=col(m,k)[sel].mean()
                frow['delta_'+k]=(col(m,k)-col('V90k',k))[sel].mean()
            folds.append(frow)
        values.append(s)
    table(dest/(tag+'_folds.csv'),folds)
    table(dest/(tag+'_summary.csv'),values)
    table(dest/(tag+'_paired.csv'),pairs)
    log('SUMMARY',tag,[(r['method'],round(r['dice'],5),round(r['bdr80'],5),round(r['hd95'],5)) for r in values])
    return values

def waitfor(indices,mode):
    last=None
    while True:
        n=sum(casefile(i,mode).is_file() for i in indices)
        if n!=last:
            log('TABLES',mode,n,'of',len(indices))
            last=n
        if n==len(indices):return
        time.sleep(8)

def probe(mode):
    waitfor(range(64),mode)
    folds=fold_indices()
    trains=[]
    held=[]
    for f,ids in enumerate(folds,1):
        train=sorted(set(range(64))-set(ids))
        assert len(train)==48 and len(ids)==16
        trains.append((mode,'fold'+str(f),train))
        held.extend((mode,int(i),'fold'+str(f)) for i in ids)
    assert sorted(t[1] for t in held)==list(range(64))
    parallel(fit_file,trains,4)
    parallel(assess,held,6)
    return summarize(mode,range(64),'probe' if mode=='core' else 'expanded')

def main():
    for mode in ('core','plus'):(dest/mode).mkdir(exist_ok=True)
    if sys.argv[1]=='plus':
        while not (dest/'probe_summary.csv').exists():time.sleep(10)
        probe('plus')
        log('COMPLETE','extended training-only probe')
        return
    lock=dest/'selection.json'
    if not lock.exists():
        rows=probe('core')
        choices=[r for r in rows if r['method'] in ('K4-B','K4-C')]
        eligible=[r for r in choices if r['delta_bdr80']>=0 and r['delta_hd95']<=0 and r['delta_dice']>0]
        selected=max(eligible,key=lambda x:(x['dice'],x['method']))['method'] if eligible else 'K4-C'
        atomic_json(lock,dict(selected=selected,eligible=[r['method'] for r in eligible],
                   reason='highest training OOF Dice subject to three directions' if eligible else 'predeclared K4-C diagnostic',
                   seed=2026,tree_iterations=80,selected_at=time.strftime('%F %T')))
    selected=json.loads(lock.read_text())['selected']
    log('LOCKED',selected)
    fit_file('core','all',list(range(64)))
    waitfor(range(64,80),'core')
    parallel(assess,[('core',i,'all',selected) for i in range(64,80)],4)
    vals=summarize('core',range(64,80),'val16')
    m=vals[1]
    atomic_json(dest/'complete.json',dict(method=selected,finished=time.strftime('%F %T'),n=16,
        target_pass=m['dice']>88 and m['delta_dice']>0 and m['delta_hd95']<=0 and m['delta_bdr80']>=0))
    log('COMPLETE','validation')
if __name__=='__main__':main()
