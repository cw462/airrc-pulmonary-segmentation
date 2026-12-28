"""Exact two-field patches and train-only reference branch weights (0.8 mm working grid)."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch
from torch.nn import functional as F
from .common import atomic, signature, write

SPACING=(.8,)*3


def ordered_indices(edges):
    """Graph order is not necessarily array order, especially inside fused junctions."""
    neighbors=defaultdict(list)
    for u,v in np.asarray(edges,dtype=np.int64):
        neighbors[int(u)].append(int(v))
        neighbors[int(v)].append(int(u))
    ends=sorted(k for k,ns in neighbors.items() if len(ns)==1)
    if not neighbors or len(ends) not in (0,2) or any(len(ns)>2 for ns in neighbors.values()):
        raise ValueError("Unexpected non-path in eligible branch")
    # A return to the same junction can be scored by the site's extractor.
    # Pure cycles already excluded there are not reintroduced here.
    closed=not ends
    chain=[min(neighbors) if closed else ends[0]]
    prev=None
    for j in range(len(edges)):
        match=sorted(i for i in neighbors[chain[-1]] if i!=prev)
        if len(match)!=(2 if closed and j==0 else 1):
            raise ValueError("Non-contiguous reference edges")
        prev=chain[-1]
        chain.append(match[0])
    expected=chain[0] if closed else ends[1]
    if chain[-1]!=expected or len(set(chain))!=len(chain)-int(closed):
        raise ValueError("Unexpected disconnected branch")
    return np.asarray(chain,dtype=np.int32)


def reference(site, gt, mask):
    if mask.shape!=gt.shape or gt.ndim!=3 or not gt.any():
        raise ValueError("Require aligned training foreground")
    pts=site.skeleton_coordinates(gt)
    graph=site.extract_reference_branches(pts,SPACING,tuple(np.eye(3).ravel()))
    _,details=site.branch_coverages(graph,mask)
    centers=np.asarray(graph['coords_zyx'],dtype=np.int32)
    if len(details)!=len(graph['branches']) or not np.all(gt[tuple(centers.T)]):
        raise ValueError("Training graph and label disagree")
    rows=[]
    cov=[]
    for b,r in zip(graph['branches'],details):
        if b['exclusion_reason']:
            continue
        if b['branch_id']!=r['branch_id'] or not 0<=r['coverage']<=1:
            raise ValueError("Reference path coverage mismatch")
        chain=ordered_indices(b['edges'])
        rows.append(np.column_stack((centers[chain],np.full(len(chain),len(cov),np.int32))))
        cov.append(float(r['coverage']))
    if not rows:
        raise ValueError("No eligible training branches")
    # Save a bounded, reproducible foreground sampling pool to avoid scanning the
    # full training segmentation for every patch. No validation masks are used.
    flat=np.flatnonzero(gt)
    if len(flat)>16384:
        flat=np.random.default_rng(2026).choice(flat,size=16384,replace=False)
    fg=np.column_stack(np.unravel_index(flat,gt.shape)).astype(np.int32)
    return dict(centers=centers,path=np.concatenate(rows),cov=np.asarray(cov,dtype=np.float64),
                shape=np.asarray(gt.shape),fg=fg)


def load_arrays(ds,case):
    arrays=ds.load_case(case)
    if len(arrays) not in (3,4):
        raise ValueError("Unknown nnUNetDataset.load_case layout")
    x,y=arrays[:2]
    if x.ndim!=4 or x.shape[0]!=1 or x.shape!=y.shape:
        raise ValueError("Expected aligned CT and segmentation [1,Z,Y,X]")
    return x[0],y[0]


@torch.no_grad()
def prepare(project,make_predictor):
    root=project.root/'train_cache'
    root.mkdir(exist_ok=True)
    tag=signature([project.fingerprint,project.vsha,'I1.full.arc.working.1'])
    start=time.monotonic()
    d=project.core.decoder
    prev=d.deep_supervision
    d.deep_supervision=False
    cache={}
    built=0
    try:
        pred=make_predictor(project.v,project.core.eval())
        for index,case in enumerate(project.train,1):
            key=signature([tag,case])
            loc=root/(key+'.npz')
            if not loc.exists():
                x,y=load_arrays(project.dataset,case)
                if not np.all((y==1)|(y==0)|(y==-1)) or not np.isfinite(x).all():
                    raise ValueError("Training label is not binary with optional ignore=-1, or CT is invalid")
                with torch.autocast("cuda",dtype=torch.float16):
                    logits=pred.predict_sliding_window_return_logits(
                        torch.from_numpy(np.array(x[None],dtype=np.float32,copy=True)))
                if tuple(logits.shape)!=(2,*x.shape) or not torch.isfinite(logits).all():
                    raise ValueError("Invalid V90k training logits")
                hard=(logits[1]>logits[0]).cpu().numpy()
                del logits
                items=reference(project.site,y==1,hard)
                with atomic(loc,True) as f:
                    np.savez_compressed(f,key=np.asarray(key),**items)
                built+=1
                del hard,items,x,y
            with np.load(loc,allow_pickle=False) as f:
                if str(f['key'])!=key:
                    raise ValueError('Cache identity error')
                item={k:f[k] for k in ('centers','path','cov','shape','fg')}
            c=item['cov']
            if not len(c) or not np.all((0<=c)&(c<=1)) or item['path'].shape[1]!=4:
                raise ValueError('Invalid train-only coverage cache')
            cache[case]=item
            print('I1 train-only reference',index,'/',len(project.train),flush=True)
            write(project.root/'cache_status.json',dict(done=index,built=built,seconds=time.monotonic()-start))
        allcov=np.concatenate([m['cov'] for m in cache.values()])
        summary=dict(n=len(cache),n_branches=len(allcov),critical=int(((allcov>=.8)&(allcov<.9)).sum()),
                     coverage_mean=float(allcov.mean()),newly_built=built,seconds=time.monotonic()-start)
        if not np.any(allcov>0):
            raise ValueError("No teacher hits. Check the train-case grid.")
        write(project.root/('cache_timing_%d.json'%time.time_ns()),summary)
        project.cache=cache
    finally:
        d.deep_supervision=prev
        torch.cuda.empty_cache()


def crop(a,origin,side,pad=0.):
    lo=np.asarray(origin,dtype=int)
    end=lo+side
    start=np.maximum(0,lo)
    stop=np.minimum(end,a.shape)
    if np.any(stop<=start):
        raise ValueError('Patch outside full image')
    arr=np.full((side,)*3,pad,dtype=np.float32)
    arr[tuple(map(slice,start-lo,stop-lo))]=a[tuple(map(slice,start,stop))]
    return arr


def transform_paths(info,origin,side,flip,valid):
    # Each time a path leaves and re-enters the crop it starts a fresh segment.
    def move(pts):
        pts=pts.astype(np.int64)-origin
        pts[:,flip]=side-1-pts[:,flip]
        keep=((pts>=0)&(pts<side)).all(axis=1)
        keep[keep]=valid[tuple(pts[keep].T)]
        return pts,keep
    centers,ok=move(info['centers'])
    path=info['path']
    pos,inside=move(path[:,:3])
    rows=np.flatnonzero(inside)
    if not rows.size:
        return centers[ok],np.zeros((0,4),np.int64),SPACING,valid,{}
    ids=path[rows,3]
    cuts=np.r_[True,(np.diff(rows)!=1)|(np.diff(ids)!=0)]
    groups=np.cumsum(cuts)-1
    # Remove isolated singletons from the arc term. Keep them as true centers.
    multi=np.bincount(groups)[groups]>=2
    meta={int(g):float(info['cov'][i]) for g,i in zip(groups[cuts&multi],ids[cuts&multi])}
    return centers[ok],np.column_stack((pos[rows][multi],groups[multi])),SPACING,valid,meta


def sample(x,y,info,rng,foreground,side=128,augment=True):
    if side%2 or x.shape!=y.shape or not np.array_equal(info['shape'],x.shape):
        raise ValueError("Inconsistent cache or odd patch size")
    shape=np.array(x.shape)
    lower=-np.maximum(0,(side-shape)//2)
    upper=np.maximum(lower,shape-side)
    if foreground:
        point=info['fg'][int(rng.integers(len(info['fg'])))]
        origin=np.clip(point-side//2,lower,upper)
    else:
        origin=rng.integers(lower,upper+1)
    # One extraction, before padding/flip/gain. Local voxels are exactly the
    # central half of the full 256^3 field. Wide samples are centered at pair midpoints.
    full=crop(x,origin-side//2,2*side)
    seg=crop(y,origin,side,-1.)
    flip=(rng.random(3)<.5) if augment else np.zeros(3,bool)
    axes=tuple(np.flatnonzero(flip))
    if axes:
        full=np.flip(full,axes).copy()
        seg=np.flip(seg,axes).copy()
    if augment:
        full*=float(rng.uniform(.9,1.1))
    f=torch.from_numpy(full)
    s=slice(side//2,side//2+side)
    local=f[s,s,s].contiguous()
    wide=F.avg_pool3d(f[None,None],2,2)[0,0]
    valid=seg>=0
    ordered=transform_paths(info,origin,side,flip,valid)
    if not valid.any() or not np.isfinite(seg).all():
        raise ValueError('No valid patch')
    return local,wide,torch.from_numpy((seg==1).astype(np.uint8)),ordered


def batch(project,k):
    rng=np.random.default_rng([2026,811,int(k)])
    keys=[project.train[int(rng.integers(len(project.train)))] for _ in range(2)]
    examples=[]
    for slot,key in enumerate(keys):
        x,y=load_arrays(project.dataset,key)
        examples.append(sample(x,y,project.cache[key],rng,slot==1))
    xx,ww,yy,ann=zip(*examples)
    return dict(data=torch.stack(xx)[:,None],wide=torch.stack(ww)[:,None],
                target=torch.stack(yy)[:,None],ordered=list(ann),keys=keys,step=k)


class Loader:
    """One CPU prefetcher. Draws depend only on absolute successful step."""
    def __init__(self,project,block):
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.project=project
        self.k=block*500
        self.end=self.k+500
        self.future=self.pool.submit(batch,project,self.k)
    def __next__(self):
        if self.k>=self.end:
            raise StopIteration
        result=self.future.result()
        self.k+=1
        if self.k<self.end:
            self.future=self.pool.submit(batch,self.project,self.k)
        return result
    def _finish(self):
        self.pool.shutdown(wait=True)
