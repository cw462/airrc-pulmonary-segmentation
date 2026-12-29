"""Patient-balanced block models. Targets are read only by fit()."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

def fold_indices():
    return np.array_split(np.random.default_rng(2026).permutation(64),4)

def fit(cases,n_iter=80):
    models={'features':cases[0]['names']}
    if not all(np.array_equal(c['names'],models['features']) for c in cases):
        raise ValueError('feature mismatch across training cases')
    for plus in (True,False):
        xx,ww,tt=[],[],[]
        for c in cases:
            pick=c['add']==plus
            if not np.any(pick):continue
            n=c['size'][pick].astype(float)
            ww.append(n/n.sum())
            xx.append(c['x'][pick])
            tt.append(np.stack([c[k][pick] for k in ('q','surface','branch')],axis=1))
        x=np.concatenate(xx)
        w=np.concatenate(ww)
        t=np.concatenate(tt)
        for j,k in enumerate(('q','surface','branch')):
            if k=='branch' and plus:continue
            model=HistGradientBoostingRegressor(random_state=2026,max_iter=n_iter,learning_rate=.06,
                 max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=2.,early_stopping=False)
            model.fit(x,t[:,j].astype(float),sample_weight=w/w.mean())
            models[(plus,k)]=model
    return models

def predict(models,c):
    if not np.array_equal(c['names'],models['features']):
        raise ValueError('feature columns differ from fitted model')
    p={k:np.zeros(len(c['add']),float) for k in ('q','surface','branch')}
    for add in (True,False):
        rows=c['add']==add
        if not np.any(rows): continue
        for k in p:
            if k=='branch' and add:continue
            p[k][rows]=np.clip(models[(add,k)].predict(c['x'][rows]),0.,1.)
    return p

def matched(c,take,seed):
    rng=np.random.default_rng(seed)
    out=np.zeros_like(take)
    for a in (True,False):
        same=c['add']==a
        for n in np.unique(c['size'][same]):
            ix=np.flatnonzero(same&(c['size']==n))
            out[ix]=rng.permutation(take[ix])
    return out

def decide(c,p,seed,mode='core',controls=True):
    unit=np.where(c['add'],1.,-1.)*(2*p['q']-.88)
    gain=unit>0
    surface=unit-2.*p['surface']
    b=surface>0
    # Branch loss is a block event. Use the predicted probability/severity
    # per block, independently of its physical size.
    gate=unit-2.*p['branch']>0
    keep=(surface-2.*p['branch'])>0
    if mode=='core':
        result={'K4-A':gain,'K4-B':b,'K4-C':keep}
    else:
        result={'K4-D':keep}
    if controls:
        result['matched']=matched(c,keep,seed)
        if mode=='core':
            result['add_only']=keep&c['add']
            result['drop_only']=keep&~c['add']
    diagnostic={}
    for a,d in [(True,'add'),(False,'drop')]:
        i=c['add']==a
        for k,take in [('proposed',i),('positive_gain',gain),('surface_reject',gain&~b),
                      ('branch_reject_alone',gain&~gate),('branch_reject_after_surface',b&~keep),
                      ('accepted',keep)]:
            diagnostic[d+'_'+k]=int(np.count_nonzero(i&take))
    return result,diagnostic
