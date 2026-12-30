"""Native prediction-defined domains, cross-fitted B reconstruction and feature cache."""
import os,sys,time,json,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from k4_io import image,paths,name,save_np,load_np
from k4_risk import _faces,_surface
from crossfit import patch_path,fold,held,fitted,tag_plus,log,js
from evaluation.skeleton_metrics import skeleton_coordinates
from evaluation.branch_metrics import extract_reference_branches,branch_coverages

out=Path(os.environ['M4'])
cache=Path(os.environ['M4_CACHE'])
def task(f,i):
    if f=='0':return fold.get(i,'0')
    return tag_plus(f,i)
def poolfile(tag,i):return cache/'pool'/(tag+'_'+name(i)+'.npz')
def featfile(tag,i):return cache/'feat'/(tag+'_'+name(i)+'.npz')
def raw(i):return cache/'raw'/(name(i)+'.npz')
def xyz(f,shape):return np.stack(np.unravel_index(f,shape),1)
def reconstruct(d):
    b=np.zeros(tuple(d['shape']),bool)
    b.ravel()[d['fg']]=True
    return b

def evidence(ct,b,idx,dist,dR):
    occ=np.zeros(len(idx),'f')
    fg=np.zeros_like(occ)
    bg=np.zeros_like(occ)
    hu=ct.ravel()[idx].clip(-1000,1100).astype('f')
    for adj,valid in _faces(idx,b.shape):
        inside=b.ravel()[adj]&valid
        value=ct.ravel()[adj].clip(-1000,1100).astype('f')
        occ+=inside
        fg+=value*inside
        bg+=value*(~inside)
    fg=fg/np.maximum(1,occ)
    bg=bg/np.maximum(1,6-occ)
    x=np.column_stack((hu,hu-fg,fg,bg,fg-bg,occ,dist.clip(0,12),dR.clip(0,12)))
    return x.astype(np.float16)

def make(i):
    t=time.monotonic()
    tags=[fold[i]]+sorted(set(tag_plus(f,i) for f in '1234' if fold[i]!=f)) if i<64 else ['0']
    tags=[tag for tag in tags if not (featfile(tag,i).is_file() and poolfile(tag,i).is_file())]
    if not tags:return
    p=paths(i)
    v,geo=image(p['v'])
    sp=np.array(geo[1][::-1])
    ct,_=image(p['ct'],geo,ct=True)
    vf=np.flatnonzero(v).astype('i')
    if i<64:
        y,_=image(p['gt'],geo)
        sk=skeleton_coordinates(y)
        graph=extract_reference_branches(sk,sp[::-1],geo[3])
        line=np.ravel_multi_index(sk.T,y.shape).astype('i')
        _,vd=branch_coverages(graph,v)
        eligible=[j for j,r in enumerate(vd) if not r['exclusion_reason']]
        edge=[];point=[];owner=[]
        for g,j in enumerate(eligible):
            br=graph['branches'][j]
            u,inv=np.unique(br['edges'].ravel(),return_inverse=True)
            w=np.bincount(inv,weights=np.repeat(br['edge_lengths_mm'],2)*.5)/br['length_mm']
            edge.extend(w);point.extend(line[u]);owner.extend([g]*len(u))
        yf=np.flatnonzero(y).astype('i')
        ys=_surface(y)
        yt=cKDTree(xyz(ys,y.shape)*sp)
        ref=dict(y=yf,line=line,edge=np.asarray(edge,'f'),point=np.asarray(point,'i'),owner=np.asarray(owner,'i'))
    else:ref={}
    save_np(raw(i),shape=v.shape,v=vf,sp=sp,**ref)
    for tag in tags:
        with np.load(patch_path(tag,i)) as z:
            moves=z['idx'][z['take']]
        b=v.copy(order='C')
        b.ravel()[moves]^=True
        extra=moves[~v.ravel()[moves]]
        bs=skeleton_coordinates(b)
        surface=_surface(b)
        neg=[]
        for adj,valid in _faces(surface,b.shape):neg.append(adj[valid&~b.ravel()[adj]&~v.ravel()[adj]])
        neg,n=np.unique(np.concatenate(neg),return_counts=True)
        add=neg[n>=2]
        cand=surface[v.ravel()[surface]]
        dist=cKDTree(bs*sp).query(xyz(cand,b.shape)*sp)[0]
        drop=cand[dist>1.2]
        idx=np.r_[drop,add].astype('i')
        coords=xyz(idx,b.shape)*sp
        dR=cKDTree(xyz(extra,b.shape)*sp).query(coords)[0] if len(extra) else np.full(len(idx),99.)
        db=np.r_[dist[dist>1.2],cKDTree(bs*sp).query(coords[len(drop):])[0]]
        base=b.ravel()[idx]
        enabled=~base|(dR>2.4)
        assert np.all(base[:len(drop)]) and not base[len(drop):].any()
        x=evidence(ct,b,idx,db,dR)
        info={}
        if i<64:
            target=(base!=y.ravel()[idx])
            _,det=branch_coverages(graph,b)
            cov=np.array([det[j]['coverage'] for j in eligible],'f')
            weight=np.array([0 if not det[j]['detected80'] else 1 if vd[j]['detected80'] else 3 for j in eligible],'f')
            s=xyz(surface,b.shape)*sp
            btree=cKDTree(s)
            ydist=btree.query(yt.data)[0]
            bdist=yt.query(s)[0]
            radius=max(np.percentile(ydist,95),np.percentile(bdist,95))
            # Estimate either a false distant addition or a hole near a stranded reference point.
            dist_y=yt.query(coords)[0]
            pts=yt.data[ydist>=max(0.,radius-float(sp.max()))]
            exposed=cKDTree(pts).query(coords)[0]<=radius+sp.max() if len(pts) else False
            risk=np.where(base,~target & exposed,~target & (dist_y>radius))
            info=dict(target=target,risk=risk,cov=cov,weight=weight,tp=int((b&y).sum()),den=int(len(yf)+b.sum()))
        save_np(poolfile(tag,i),idx=idx,base=base,enabled=enabled,shape=b.shape,fg=np.flatnonzero(b).astype('i'),
                bs=np.ravel_multi_index(bs.T,b.shape).astype('i'),extra=extra.astype('i'),**info)
        save_np(featfile(tag,i),x=x)
        log('POOL',tag,name(i),'D',int((enabled&base).sum()),'A',len(add),'seconds',round(time.monotonic()-t,1))
    return i

if __name__=='__main__':
    ids=sorted(range(64),key=lambda i:(fold[i] not in ('2','3','4'),i))
    log('PROBE_BUILD',len(ids))
    with ProcessPoolExecutor(6) as workers:
        list(workers.map(make,ids))
        log('TRAIN_POOLS_DONE')
        list(workers.map(make,range(64,80)))
    log('POOLS_DONE')
