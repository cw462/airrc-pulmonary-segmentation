"""Single-view input stream, the exact Vmatch step-indexed sampling protocol."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch
from .common import write

SPACING=(.8,)*3


def foreground(gt):
    flat=np.flatnonzero(gt)
    if not len(flat):
        raise ValueError('Empty PA training mask')
    if len(flat)>16384:
        flat=np.random.default_rng(2026).choice(flat,size=16384,replace=False)
    return np.column_stack(np.unravel_index(flat,gt.shape)).astype(np.int32)


def load_arrays(ds,case):
    arrays=ds.load_case(case)
    if len(arrays) not in (3,4):
        raise ValueError("Unknown nnUNetDataset.load_case layout")
    x,y=arrays[:2]
    if x.ndim!=4 or x.shape[0]!=1 or x.shape!=y.shape:
        raise ValueError("Expected aligned CT and segmentation [1,Z,Y,X]")
    return x[0],y[0]


@torch.no_grad()
def prepare(project):
    from .profile import skeleton
    t0=time.monotonic()
    project.cache={}
    for case in project.train:
        _,y=load_arrays(project.dataset,case)
        mask=(y==1)
        axis=skeleton(mask,project.site.skeleton_coordinates)
        project.cache[case]=dict(shape=np.asarray(y.shape),fg=foreground(mask),
                                 points=np.argwhere(axis).astype(np.int32))
    write(project.root/('cache_timing_%d.json'%time.time_ns()),dict(
        n=len(project.train),teacher_forwards=0,seconds=time.monotonic()-t0))
    return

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
    center=np.zeros_like(seg,dtype=bool)
    rel=info['points']-origin
    rel=rel[((rel>=0)&(rel<side)).all(1)]
    center[tuple(rel.T)]=True
    flip=(rng.random(3)<.5) if augment else np.zeros(3,bool)
    axes=tuple(np.flatnonzero(flip))
    if axes:
        full=np.flip(full,axes).copy()
        seg=np.flip(seg,axes).copy()
        center=np.flip(center,axes).copy()
    if augment:
        full*=float(rng.uniform(.9,1.1))
    local=torch.from_numpy(full)
    valid=seg>=0
    ordered=(torch.from_numpy(valid),torch.from_numpy(center))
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
                target=torch.stack(yy)[:,None],keys=keys,step=k,
                valid=torch.stack([a[0] for a in ann])[:,None],
                axis=torch.stack([a[1] for a in ann])[:,None])


class Loader:
    """One CPU prefetcher. Draws depend only on absolute successful step."""
    def __init__(self,project,block):
        self.sample=batch
        if project.arm=='K2':
            from .profile import batch as surface_batch
            self.sample=surface_batch
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.project=project
        self.k=block*500
        self.end=self.k+500
        self.future=self.pool.submit(self.sample,project,self.k)
    def __next__(self):
        if self.k>=self.end:
            raise StopIteration
        result=self.future.result()
        self.k+=1
        if self.k<self.end:
            self.future=self.pool.submit(self.sample,self.project,self.k)
        return result
    def _finish(self):
        self.pool.shutdown(wait=True)
