"""Combine H1 margin, K4-C block and M1 path evidence on the native V90k grid."""
import os,time
from pathlib import Path
from itertools import product
import numpy as np
import joblib
from scipy.special import expit
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from k4_io import paths,image,name,save_np,load_np,root as k4
from k4_select import predict,fold_indices,decide
root=Path(os.environ['M2'])

def block(i,idx,base):
    with np.load(k4/'data'/('core_'+name(i)+'.npz')) as f:
        c={k:f[k] for k in ('idx','group','add','size','x','names')}
    if i<64:
        fold=next(j for j,ids in enumerate(fold_indices(),1) if i in ids)
        model=joblib.load(k4/'models'/('core_fold%d.joblib'%fold))
        with threadpool_limits(limits=1):
            p=predict(model,c)
        take=decide(c,p,2026+i,controls=False)[0]['K4-C']
    else:
        p=load_np(k4/'results/core'/(name(i)+'_decision.npz'))
        assert all(np.array_equal(p[key],c[key]) for key in ('idx','group'))
        take=p['take']
    pos=np.searchsorted(idx,c['idx'])
    group=c['group']
    assert np.array_equal(idx[pos],c['idx']) and np.array_equal(base[pos],~c['add'][group])
    k=np.zeros_like(base)
    k[pos]=take[group]
    u=np.zeros((len(idx),5),np.float32)
    u[pos]=np.column_stack((np.ones(len(take)),np.where(c['add'],p['q'],1.-p['q']),
                            p['surface'],p['branch'],np.log1p(c['size'])))[group]
    return k,u

def neighbours(v,idx,coords,flips):
    # Count local foreground density under the four frozen masks.
    counts=np.zeros((len(idx),4),np.float32)
    for j,flip in enumerate((None,*flips)):
        if flip is not None:v.ravel()[idx[flip]]^=True
        for dz,dy,dx in product((-1,0,1),repeat=3):
            loc=coords+(dz,dy,dx)
            good=((loc>=0)&(loc<v.shape)).all(1)
            counts[good,j]+=v[tuple(loc[good].T)]
        if flip is not None:v.ravel()[idx[flip]]^=True
    return counts/27.

def attach(v,idx,take):
    """Propagate only through new candidates connected to surviving V by a 26-neighbour path."""
    base=v.ravel()[idx]
    drop=idx[base&take]
    out=take&base
    pending=np.flatnonzero(~base&take)
    volume=v.copy(order='C')
    volume.ravel()[drop]=False
    coords=np.column_stack(np.unravel_index(idx[pending],v.shape))
    while len(pending):
        hit=np.zeros(len(pending),bool)
        for d in product((-1,0,1),repeat=3):
            pts=coords+d
            ok=((pts>=0)&(pts<v.shape)).all(1)
            hit[ok]|=volume[tuple(pts[ok].T)]
        if not hit.any():break
        volume.ravel()[idx[pending[hit]]]=True
        out[pending[hit]]=True
        pending,coords=pending[~hit],coords[~hit]
    return out

def one(i,dest):
    start=time.monotonic()
    data=load_np(root/'maps'/(name(i)+'.npz'))
    v,geo=image(paths(i)['v'])
    v=np.ascontiguousarray(v)
    idx=data['idx']
    coords=np.column_stack(np.unravel_index(idx,v.shape))
    base=v.ravel()[idx]
    h,m,valid=[data[j] for j in ('h','m','valid')]
    k,u=block(i,idx,base)
    exists,q,surf,branch,_=u.T
    z=data['mfeat'].astype('f')
    margin=data['margin'].astype('f')
    support=neighbours(v,idx,coords,(h,k,m))
    signed=np.where(base,-1.,1.)[:,None]*margin
    # A uses H1 for the wall, K4-C for component gain, M1 for low-risk extensions.
    axis=z[:,8]>.5
    far=np.maximum(expit(z[:,3]),expit(z[:,5]))*valid
    critical=base & (axis | (branch>.15) | (z[:,7]>.45))
    veto=critical | (~base & ((surf>.20) | (far>.55)))
    wall=h & ((exists==0) | (q>.32) | k | m)
    branch_add=m & ~base & (z[:,11]>.55) & (far<.20) & ((z[:,9]>=.30)|(signed[:,1]>-1.0))
    accept=(wall|k|branch_add|(m & h)) & ~veto
    evidence=np.column_stack((base,h,k,m,valid,margin,margin[:,1]-margin[:,0],signed,u,z,support))
    x=evidence.astype(np.float16)
    assert np.isfinite(x).all()
    out=dict(idx=idx,base=base,h=h,k=k,m=m,x=x,critical=critical,
             surface=surf.astype('f2'),risk=far.astype('f2'),branch=branch.astype('f2'))
    if i>=64:
        out['a']=attach(v,idx,accept)
    else:
        y,_=image(paths(i)['gt'],geo)
        gt=y.ravel()[idx]
        outside=~base&~gt
        distant=np.zeros(len(idx),bool)
        sp=np.array(geo[1][::-1])
        if outside.any():
            tree=cKDTree(np.column_stack(np.unravel_index(np.flatnonzero(y),y.shape))*sp)
            distant[outside]=tree.query(coords[outside]*sp)[0]>1.6
        from evaluation.skeleton_metrics import skeleton_coordinates
        line=np.ravel_multi_index(np.asarray(skeleton_coordinates(y)).T,y.shape)
        out['target']=np.column_stack((gt!=base,distant,np.isin(idx,line)))
    save_np(dest,**out)
    print(time.strftime('%F %T'),name(i),x.shape,'H K M',h.sum(),k.sum(),m.sum(),'seconds',round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    order=list(range(64,80))+list(range(64))
    print(time.strftime('%F %T'),'waiting for sparse maps',flush=True)
    while order:
        for i in order.copy():
            dest=root/'features'/(name(i)+'.npz')
            if not dest.exists():
                if not (root/'maps'/(name(i)+'.npz')).exists():continue
                one(i,dest)
            order.remove(i)
        if order:time.sleep(5)
    print(time.strftime('%F %T'),'FEATURES_DONE',flush=True)
