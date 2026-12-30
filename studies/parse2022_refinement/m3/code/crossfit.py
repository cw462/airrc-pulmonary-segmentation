"""Nested cross-fitting of the block selector and M2-B on the original 64 training cases."""
import time, os, json
from pathlib import Path
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import joblib
from k4_io import name, paths, image, root as K4, load_np, save_np
from k4_select import fold_indices, predict, fit, decide

root=Path(os.environ['M3'])
cache=Path(os.environ['M3_CACHE'])
previous=Path(os.environ['M2'])
fold={int(i):str(j) for j,ids in enumerate(fold_indices(),1) for i in ids}
parts='1234'
def tags(n):
    return [''.join(p) for p in combinations(parts,n)]
def tag_plus(tag,i):
    return ''.join(sorted(set(tag+fold[i])))
def held(tag):
    return [i for i in range(64) if fold[i] in tag]
def fitted(tag):
    return [i for i in range(64) if fold[i] not in tag]
def log(*args):print(time.strftime('%F %T'),*args,flush=True)
def js(path,row):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(row,allow_nan=False,indent=1))
    tmp.replace(path)
def datafile(i):
    return K4/'data'/('core_'+name(i)+'.npz')
def columns(i,keys):
    with np.load(datafile(i)) as f:return {k:f[k] for k in keys}
def model_path(tag):
    return root/'models'/('K4_hold_'+tag+'.joblib')
def overlay_path(tag,i):
    return cache/'k4'/(tag+'_'+name(i)+'.npz')
def b_path(tag):
    return root/'models'/('B_hold_'+tag+'.pt')
def cand_path(tag,i):
    return cache/'base'/(tag+'_'+name(i)+'.npz')
def patch_path(tag,i):
    return cache/'patches'/(tag+'_'+name(i)+'.npz')
def one_model(tag):
    path=model_path(tag)
    if path.exists():return
    t=time.monotonic()
    rows=[columns(i,('x','add','size','names','surface','q','branch')) for i in fitted(tag)]
    mdl=fit(rows)
    tmp=path.with_suffix('.part')
    joblib.dump(mdl,tmp,compress=3)
    tmp.replace(path)
    log('K4_FIT',tag,len(rows),'seconds',round(time.monotonic()-t,1))

def one_case(i):
    cases=[tag for n in (3,2) for tag in tags(n) if fold[i] in tag and not overlay_path(tag,i).exists()]
    if not cases:return
    with np.load(previous/'features'/(name(i)+'.npz')) as f:
        idx,base=f['idx'],f['base']
    c=columns(i,('x','add','size','names','idx','group'))
    g=c['group']
    pos=np.searchsorted(idx,c['idx'])
    assert np.array_equal(idx[pos],c['idx']) and np.array_equal(base[pos],~c['add'][g])
    v,_=image(paths(i)['v'])
    coords=np.column_stack(np.unravel_index(idx,v.shape))
    nbr=np.zeros((len(idx),27),np.int32)
    padded=np.pad(v,1)
    z,y,x=(coords+1).T
    for j,(dz,dy,dx) in enumerate(np.ndindex(3,3,3)):
        nbr[:,j]=np.ravel_multi_index((z+dz-1,y+dy-1,x+dx-1),padded.shape)
    for tag in cases:
        p=predict(joblib.load(model_path(tag)),c)
        take=decide(c,p,2026+i,controls=False)[0]['K4-C']
        k=np.zeros_like(base)
        k[pos]=take[g]
        u=np.zeros((len(idx),5),np.float32)
        u[pos]=np.column_stack((np.ones(len(take)),np.where(c['add'],p['q'],1.-p['q']),
                      p['surface'],p['branch'],np.log1p(c['size'])))[g]
        loc=nbr[k,13]
        padded.ravel()[loc]^=True
        density=padded.ravel()[nbr].sum(1)/27.
        padded.ravel()[loc]^=True
        save_np(overlay_path(tag,i),k=k,u=u.astype('f2'),density=density.astype('f2'),
                surface=u[:,2].astype('f2'),branch=u[:,3].astype('f2'),
                branch_veto=u[:,3]>.15,surface_veto=u[:,2]>.2,q_pass=u[:,1]>.32)
    log('K4_FEATURES',name(i),len(cases))

def case(tag,i,training=False):
    if i>=64:
        assert tag=='0' and not training
    else:
        assert fold[i] in tag
    with np.load(previous/'features'/(name(i)+'.npz')) as f:
        keys=('x','target') if training else ('x','idx','base','h','k','m','critical','surface','branch','risk')
        d={k:f[k] for k in keys}
    if len(tag)>1:
        p=load_np(overlay_path(tag,i))
        d['x'][:,2]=p['k']
        d['x'][:,10:15]=p['u']
        d['x'][:,49]=p['density']
        if not training:
            d.update(p)
            d['critical']=d['base'] & ((d['x'][:,23]>.5)|p['branch_veto']|(d['x'][:,22].astype('f')>.45))
    return d

if __name__=='__main__':
    assert sorted(fold)==list(range(64))
    js(root/'splits'/'folds.json',{tag:{'fit':[name(i) for i in fitted(tag)],'hold':[name(i) for i in held(tag)]} for n in (1,2,3) for tag in tags(n)})
    log('BEGIN_K4',len(os.sched_getaffinity(0)),'available cores')
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(one_model,tags(2)+tags(3)))
        list(pool.map(one_case,range(64)))
    log('K4_DONE')
