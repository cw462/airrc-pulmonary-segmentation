"""Single local view. Compute physical endpoint weights before cropping."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch
from .common import atomic, signature, write

SPACING=(.8,)*3


def foreground(gt):
    flat=np.flatnonzero(gt)
    if not len(flat):
        raise ValueError('Empty PA training mask')
    if len(flat)>16384:
        flat=np.random.default_rng(2026).choice(flat,size=16384,replace=False)
    return np.column_stack(np.unravel_index(flat,gt.shape)).astype(np.int32)


def reference(site,gt,mask):
    if gt.shape!=mask.shape or gt.ndim!=3 or not gt.any():
        raise ValueError('Need aligned training-grid images')
    graph=site.extract_reference_branches(site.skeleton_coordinates(gt),SPACING,tuple(np.eye(3).ravel()))
    _,details=site.branch_coverages(graph,mask)
    centers=np.asarray(graph['coords_zyx'],dtype=np.int32)
    if len(details)!=len(graph['branches']) or not np.all(gt[tuple(centers.T)]):
        raise ValueError('Training graph and label disagree')
    rows,coeff,cov=[],[],[]
    for b,r in zip(graph['branches'],details):
        if b['exclusion_reason']: continue
        if b['branch_id']!=r['branch_id'] or not 0<=r['coverage']<=1:
            raise ValueError('Reference path coverage mismatch')
        ids,inverse=np.unique(np.asarray(b['edges']).ravel(),return_inverse=True)
        edge=np.asarray(b['edge_lengths_mm'],np.float64)
        weights=np.bincount(inverse.ravel(),weights=np.repeat(edge*.5,2))/b['length_mm']
        if not np.isclose(weights.sum(),1.,atol=1.e-8) or not np.isclose(
               np.dot(weights,mask[tuple(centers[ids].T)]),r['coverage'],atol=1.e-8):
            raise ValueError('Cached physical coverage disagrees with site branch scorer')
        rows.append(np.column_stack((centers[ids],np.full(len(ids),len(cov),np.int32))))
        coeff.append(weights)
        cov.append(float(r['coverage']))
    if not rows: raise ValueError('No eligible branches')
    path=np.concatenate(rows)
    return dict(centers=centers,path=path,cov=np.asarray(cov,np.float64),
                hit=mask[tuple(path[:,:3].T)].astype(np.uint8),coeff=np.concatenate(coeff),
                fg=foreground(gt),shape=np.asarray(gt.shape))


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
    if project.arm=='Vmatch':
        t0=time.monotonic()
        project.cache={}
        for case in project.train:
            _,y=load_arrays(project.dataset,case)
            project.cache[case]=dict(shape=np.asarray(y.shape),fg=foreground(y==1))
        write(project.root/('cache_timing_%d.json'%time.time_ns()),dict(
            n=len(project.train),teacher_forwards=0,seconds=time.monotonic()-t0))
        return
    root=project.root/'train_cache'
    root.mkdir(exist_ok=True)
    tag=signature([project.fingerprint,project.vsha,'J.full.arc.1'])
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
                item={k:f[k] for k in ('centers','path','cov','shape','fg','hit','coeff')}
            c=item['cov']
            if not len(c) or not np.all((0<=c)&(c<=1)) or item['path'].shape[1]!=4:
                raise ValueError('Invalid train-only coverage cache')
            cache[case]=item
            print('J train-only reference',index,'/',len(project.train),flush=True)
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
    # Original arc weights include exactly half the edge at a crop cut.
    # Re-entering fragments use the same full branch ID, never an artificial chord.
    if 'centers' not in info: return (valid,None,None)
    def move(pts):
        pts=pts.astype(np.int64)-origin
        pts[:,flip]=side-1-pts[:,flip]
        keep=((pts>=0)&(pts<side)).all(axis=1)
        keep[keep]=valid[tuple(pts[keep].T)]
        return pts,keep
    centers,ok=move(info['centers'])
    path=info['path']
    pos,inside=move(path[:,:3])
    ids=path[inside,3]
    unique,inverse=np.unique(ids,return_inverse=True)
    arc=(pos[inside],inverse.ravel(),info['coeff'][inside],info['hit'][inside],info['cov'][unique])
    return valid,centers[ok],arc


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
    full=crop(x,origin,side)
    seg=crop(y,origin,side,-1.)
    flip=(rng.random(3)<.5) if augment else np.zeros(3,bool)
    axes=tuple(np.flatnonzero(flip))
    if axes:
        full=np.flip(full,axes).copy()
        seg=np.flip(seg,axes).copy()
    if augment:
        full*=float(rng.uniform(.9,1.1))
    local=torch.from_numpy(full)
    valid=seg>=0
    ordered=transform_paths(info,origin,side,flip,valid)
    if not valid.any() or not np.isfinite(seg).all():
        raise ValueError('No valid patch')
    return local,torch.from_numpy((seg==1).astype(np.uint8)),ordered


def batch(project,k):
    rng=np.random.default_rng([2026,811,int(k)])
    keys=[project.train[int(rng.integers(len(project.train)))] for _ in range(2)]
    examples=[]
    for slot,key in enumerate(keys):
        x,y=load_arrays(project.dataset,key)
        examples.append(sample(x,y,project.cache[key],rng,slot==1))
    xx,yy,ann=zip(*examples)
    return dict(data=torch.stack(xx)[:,None],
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
