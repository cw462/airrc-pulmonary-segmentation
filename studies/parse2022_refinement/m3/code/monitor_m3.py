"""Training-only ranking probe and locked full-cohort evaluations."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import time, json, csv
from pathlib import Path
import numpy as np
from crossfit import root,fold,name,log,js,patch_path
from m3_jobs import modes,names,pred_path,finished
from m3_eval import evaluate,summarize
from k4_io import save_np

report=root/'report'
cv=report/'probe'
rulefile=cv/'policy.json'
def data(i,keys):
    f=fold[i] if i<64 else '0'
    with np.load(patch_path(f,i)) as z:
        return {k:z[k] for k in keys}
def predictions(i,mode,loc):
    with np.load(pred_path(fold[i] if i<64 else '0',mode,i)) as z:
        assert np.array_equal(loc,z['loc'])
        return z['p']

def scorefield(mode,arr,d):
    q,r,h=arr.T
    signal=q.copy()
    if mode=='risk':
        signal-=.21*r+.12*h
        signal[(r>=.5)|(h>=.65)]=-1.
    signal[~d['safe']]=-1.
    return signal

def decide(mode,arr,d,threshold):
    field=scorefield(mode,arr,d)
    proposed=field>threshold
    if mode!='risk' or not np.any(proposed):return proposed
    # Allocate one branch-risk budget per predicted segment, paying once per section.
    ids=np.flatnonzero(proposed)
    g=d['group'][ids]
    values,starts,inv=np.unique(g,return_index=True,return_inverse=True)
    risk=np.zeros(len(values))
    priority=np.zeros(len(values))
    np.maximum.at(risk,inv,arr[ids,1])
    np.maximum.at(priority,inv,field[ids]-threshold)
    segment=d['segment'][ids[starts]]
    remaining={}
    accept=np.zeros(len(values),bool)
    for j in np.argsort(-priority,kind='stable'):
        k=int(segment[j])
        budget=remaining.get(k,.40)
        if risk[j]<=budget:
            remaining[k]=budget-risk[j]
            accept[j]=True
    proposed[ids]=accept[inv]
    return proposed

def write_csv(path,rows):
    tmp=path.with_suffix('.part')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def calibration():
    cv.mkdir(exist_ok=True)
    table=[]
    grid={m:[] for m in ('multi','risk')}
    for i in range(64):
        d=data(i,('loc','tab','target','safe','skel','segment','group'))
        fp=d['target'][:,0]>.5
        tp=~fp
        fields={'B_probability':1.-d['tab'][:,51].astype('f'),'B_utility':-d['tab'][:,52].astype('f')}
        for m in modes:
            arr=predictions(i,m,d['loc'])
            fields[names[m]]=arr[:,0]
            if m in grid:
                s=scorefield(m,arr,d)
                if tp.any():grid[m].append(s[tp])
        for m,values in fields.items():
            if not fp.any() or not tp.any():continue
            ix=np.argsort(-values,kind='stable')
            ends=np.r_[0,np.flatnonzero(np.diff(values[ix]))+1,len(ix)]
            lost=np.r_[0,np.cumsum(tp[ix])][ends]
            for cap in (.05,.10):
                j=np.flatnonzero(lost<=cap*tp.sum())[-1]
                table.append(dict(fold=fold[i],mode=m,tp_cap_pct=100*cap,fp_recall_pct=100*(ends[j]-lost[j])/fp.sum(),
                                  tp_loss_pct=100*lost[j]/tp.sum(),skel_loss=int(np.sum(d['skel'][ix[:ends[j]]]))))
    agg=[]
    for f in ['all','1','2','3','4']:
        for cap in [5.,10.]:
            for m in fields:
                rows=[t for t in table if t['mode']==m and t['tp_cap_pct']==cap and (f=='all' or t['fold']==f)]
                if not rows:continue
                agg.append(dict(fold=f,method=m,cap_pct=cap,n=len(rows),fp_recall_pct=float(np.mean([t['fp_recall_pct'] for t in rows])),
                                actual_tp_loss_pct=float(np.mean([t['tp_loss_pct'] for t in rows])),
                                skel_lost=sum(t['skel_loss'] for t in rows)))
    write_csv(cv/'ranking.csv',agg)
    # A single global cutoff for each final model. The cap applies to the
    # patient-balanced, cross-fitted training sample before connectivity checks.
    cut={}
    for mode,groups in grid.items():
        a=np.concatenate(groups)
        w=np.concatenate([np.full(len(g),1./len(g)) for g in groups])
        order=np.argsort(a)
        q=a[order[np.searchsorted(w[order].cumsum(),.95*len(groups))]]
        cut[mode]=max(.56,float(q))
    for r in agg:
        if r['fold']=='all' and r['cap_pct']==5:log('RANK',r)
    js(rulefile,dict(fitted_on='64 outer-fold predictions only',cutoff=cut,seed=2026))
    log('LOCKED',cut)

def cmp_file(i):return root/'scores'/(name(i)+'.json')
def cmp(i):
    f=fold[i] if i<64 else '0'
    d=data(i,('idx','take','loc','safe','group','segment'))
    active=modes if i<64 else ('multi','risk')
    cut={m:.56 for m in modes} if i<64 else json.loads(rulefile.read_text())['cutoff']
    masks={names[m]:decide(m,predictions(i,m,d['loc']),d,cut[m]) for m in active}
    rows=evaluate(i,d['idx'],d['take'],d['loc'],masks)
    for r in rows:r.update(case=name(i),fold=f)
    js(cmp_file(i),rows)
    log('SCORED',name(i),[(r['method'],round(r['dice'],4)) for r in rows])

def ready(i):
    f=fold[i] if i<64 else '0'
    return all(finished(f,m).exists() for m in (modes if i<64 else ('multi','risk')))

def main():
    todo=[i for i in list(range(64,80))+list(range(64)) if not cmp_file(i).exists()]
    pending={}
    log('WAITING',len(todo))
    with ProcessPoolExecutor(max_workers=5) as pool:
        while todo or pending:
            if not rulefile.exists() and all(ready(i) for i in range(64)):
                calibration()
            for i in todo.copy():
                if len(pending)>=5:break
                if not ready(i):continue
                pending[pool.submit(cmp,i)]=i
                todo.remove(i)
            if pending:
                done,_=wait(pending,timeout=4,return_when=FIRST_COMPLETED)
                for task in done:
                    task.result()
                    pending.pop(task)
            else:time.sleep(4)
            for ids,path in [(range(64),cv),(range(64,80),report/'validation')]:
                if not (path/'REPORT.md').is_file() and all(cmp_file(i).exists() for i in ids):
                    rows=[r for i in ids for r in json.loads(cmp_file(i).read_text())]
                    summarize(rows,path)
                    log('SUMMARY',path)
    (report/'A_COMPLETE').write_text(time.ctime())
if __name__=='__main__':main()
