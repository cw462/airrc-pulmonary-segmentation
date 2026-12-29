"""K1 training only. Cache native hard decisions, projected to the exact Vmatch crop grid.

One byte/voxel on disk, mmap only the sampled crop. The original teacher
cache and any Probe outputs remain read-only. No teacher calls at inference.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

from .common import atomic, check_split, digest, signature, write

SPACING=(.8,)*3
NAMES=('ct','gt','v90k','h3_02000','j3_02000')
BITS={'v':1,'add':2,'drop':4,'center':8,'far':16}
MIN_ALIGNMENT=.90


def _check(cond, message):
    if not cond:
        raise ValueError(message)


def foreground(gt):
    flat=np.flatnonzero(gt)
    if not len(flat):
        raise ValueError('Empty PA training mask')
    if len(flat)>16384:
        flat=np.random.default_rng(2026).choice(flat,size=16384,replace=False)
    return np.column_stack(np.unravel_index(flat,gt.shape)).astype(np.int32)


def _arrays(ds, case):
    arrays=ds.load_case(case)
    _check(len(arrays) in (3,4), 'Unknown nnUNetDataset.load_case layout')
    x,y=arrays[:2]
    _check(x.ndim==4 and x.shape[0]==1 and x.shape==y.shape,
           'Expected aligned CT and segmentation [1,Z,Y,X]')
    return x[0],y[0],arrays[-1]


def load_arrays(ds, case):
    return _arrays(ds,case)[:2]


def _geo(im):
    nc=(im.GetNumberOfComponentsPerPixel() if hasattr(im,'GetNumberOfComponentsPerPixel')
        else im.GetNumberOfComponents())
    _check(im.GetDimension()==3 and nc==1,
           'Expected single-channel 3D native data')
    return im.GetSize(),im.GetOrigin(),im.GetDirection(),im.GetSpacing()


def _same(a,b):
    return np.shape(a)==np.shape(b) and np.allclose(a,b,rtol=0,atol=1e-5)


def projection(geo, props, transpose, target):
    """Return indices in the transposed native grid, in preprocessed array order.

    nnU-Net transposes first, crops second and resamples third. The spacing
    from the image reader is in *untransposed* ZYX, sitk_stuff in physical XYZ.
    No shape-only fallback is allowed.
    """
    order=tuple(int(i) for i in transpose)
    _check(sorted(order)==[0,1,2], 'Invalid transpose_forward')
    size,origin,direction,spacing=geo
    zyx=np.array(size[::-1])[list(order)]
    native_spacing=np.array(spacing[::-1],float)
    _check(np.all(np.isfinite(native_spacing)&(native_spacing>0)), 'Invalid spacing')
    _check(isinstance(props,dict) and all(k in props for k in (
        'shape_before_cropping','bbox_used_for_cropping',
        'shape_after_cropping_and_before_resampling','spacing')),
        'Missing original crop metadata in case properties')
    _check(_same(props['spacing'],native_spacing), 'Reader and native spacing disagree')
    for key,value in (('spacing',spacing),('origin',origin),('direction',direction)):
        if key in props.get('sitk_stuff',{}):
            _check(_same(props['sitk_stuff'][key],value), 'Native '+key+' mismatch')
    _check(np.array_equal(zyx,props['shape_before_cropping']), 'Shape/transpose mismatch')
    raw=np.asarray(props['bbox_used_for_cropping'])
    box=raw.astype(np.int64)
    _check(box.shape==(3,2) and np.array_equal(raw,box) and
           np.all((box[:,0]>=0)&(box[:,1]<=zyx)&(box[:,1]>box[:,0])), 'Invalid crop bounds')
    dims=box[:,1]-box[:,0]
    _check(np.array_equal(dims,props['shape_after_cropping_and_before_resampling']),
           'Preprocessing crop size mismatch')
    dst=np.asarray(target,dtype=np.int64)
    _check(dst.shape==(3,) and np.all(dst>0), 'Invalid resampled shape')
    expected=dims*native_spacing[list(order)]/np.asarray(SPACING)
    _check(np.all(np.abs(expected-dst)<=.501), 'Expected 0.8 mm preprocessed shape')
    # Nearest native sample to each target voxel center. Half ties go upward.
    ix=tuple(lo+((2*np.arange(n,dtype=np.int64)+1)*s)//(2*n)
             for lo,s,n in zip(box[:,0],dims,dst))
    return order, ix


def project_native(raw,mapping):
    order,ix=mapping
    return raw.transpose(order)[np.ix_(*ix)]


def _native_mask(path,geo,mapping):
    import SimpleITK as sitk
    im=sitk.ReadImage(str(path))
    _check(all(_same(a,b) for a,b in zip(_geo(im),geo)), 'Native CT and mask geometry differ')
    z=sitk.GetArrayViewFromImage(im)
    _check(all(((a==0)|(a==1)).all() for a in z) and z.any(),
           'Expected nonempty binary native training mask')
    return project_native(z,mapping).astype(bool,copy=False)


def _far(gt):
    """Exactly >1.6 mm from GT foreground on the isotropic 0.8 mm grid."""
    from scipy.ndimage import binary_dilation
    z,y,x=np.ogrid[-2:3,-2:3,-2:3]
    sphere=(x*x+y*y+z*z)<=4
    box=[]
    for axis in range(3):
        indices=np.flatnonzero(gt.any(axis=tuple(i for i in range(3) if i!=axis)))
        box.append(slice(max(0,indices[0]-2),indices[-1]+3))
    box=tuple(box)
    far=np.ones_like(gt)
    far[box]=~binary_dilation(gt[box],structure=sphere)
    return far


def _dice(gt,mask):
    return 2.*np.count_nonzero(gt & mask)/(np.count_nonzero(gt)+np.count_nonzero(mask))


def encode(paths,site,y,props,transpose):
    import SimpleITK as sitk
    reader=sitk.ImageFileReader()
    reader.SetFileName(str(paths['ct']))
    reader.ReadImageInformation()
    geo=_geo(reader)
    mapping=projection(geo,props,transpose,y.shape)
    read=lambda name:_native_mask(paths[name],geo,mapping)
    _check(all(((a==1)|(a==0)|(a==-1)).all() for a in y), 'Invalid training labels')
    gt=y==1
    _check(gt.any(), 'Empty foreground in preprocessed train label')
    align=_dice(gt,read('gt'))
    _check(align>=MIN_ALIGNMENT, f'Preprocessed vs native foreground Dice {align:.6f} < {MIN_ALIGNMENT}. Check crop, transpose and mask identity')
    valid=y>=0
    v=read('v90k') & valid
    d0=_dice(gt,v)
    _check(d0>0,'V90k and train GT have no overlap')
    packed=v.astype(np.uint8)
    packed[read('j3_02000') & ~v & valid] |= BITS['add']
    packed[v & ~read('h3_02000')] |= BITS['drop']
    centers=np.asarray(site.skeleton_coordinates(gt))
    _check(centers.ndim==2 and centers.shape[1]==3 and len(centers) and
           np.array_equal(centers,centers.astype(np.int64)), 'Expected GT centerline coordinates [N,3]')
    points=centers.astype(np.int64,copy=False)
    _check(((points>=0)&(points<np.array(gt.shape))).all() and gt[tuple(points.T)].all(),
           'GT centerline lies outside the working foreground')
    packed[tuple(points.T)] |= BITS['center']
    packed[_far(gt) & valid] |= BITS['far']
    counts={name:int(np.count_nonzero(packed&bit)) for name,bit in BITS.items()}
    return packed,dict(dice=d0,alignment=align,shape=list(gt.shape),counts=counts)


def _train_paths(project,case):
    tr,va=check_split(project.v.SPLIT)
    _check(list(project.train)==tr and case in tr and case not in va,
           'K1 cache restricted to the exact original train64')
    base=Path(project.teacher_cache)
    return {kind:base/kind/(case+'.nii.gz') for kind in NAMES}


def _prepare_case(project,case,root):
    paths=_train_paths(project,case)
    files=[(kind,path.stat().st_size,path.stat().st_mtime_ns) for kind,path in paths.items()]
    stamp=signature([project.cache_id,project.fingerprint,case,files,
                     list(project.v.PLANS.transpose_forward),digest(__file__)])
    loc,meta=root/(stamp+'.npy'),root/(stamp+'.json')
    _,y,props=_arrays(project.dataset,case)
    built=not (loc.exists() and meta.exists())
    if built:
        mask,stats=encode(paths,project.site,y,props,project.v.PLANS.transpose_forward)
        with atomic(loc,binary=True) as f:
            np.save(f,mask,allow_pickle=False)
        del mask
        write(meta,dict(key=stamp,sha256=digest(loc),**stats))
    info=json.loads(meta.read_text(encoding='utf-8'))
    _check(info['key']==stamp and list(y.shape)==info['shape'] and
           (built or digest(loc)==info['sha256']), 'Stale or corrupt local K1 target cache')
    packed=np.load(loc,mmap_mode='r',allow_pickle=False)
    _check(packed.shape==y.shape and packed.dtype==np.uint8, 'K1 cached grid mismatch')
    return dict(**info,path=loc,fg=foreground(y==1)),built


@torch.no_grad()
def prepare(project,make_predictor):
    """Uses the sealed train64 predictions only. Never generate a teacher in this loader."""
    del make_predictor
    start=time.monotonic()
    root=Path(project.root)/'train_cache'
    root.mkdir(exist_ok=True)
    tr,_=check_split(project.v.SPLIT)
    _check(list(project.train)==tr, 'Train split mismatch')
    meta={}
    built=0
    for i,key in enumerate(tr,1):
        item,new=_prepare_case(project,key,root)
        meta[key]=item
        built+=int(new)
        print('K1 train-only projection',i,'/',len(tr),'GT alignment',round(item['alignment'],5),flush=True)
        write(project.root/'cache_status.json',dict(done=i,built=built,seconds=time.monotonic()-start))
    counts={name:sum(x['counts'][name] for x in meta.values()) for name in BITS}
    _check(counts['add']>0 and counts['drop']>0,'No directed train candidates. Check cache checkpoints.')
    write(project.root/('cache_timing_%d.json'%time.time_ns()),dict(
        n=len(tr),newly_built=built,teacher_forwards=0,seconds=time.monotonic()-start,
        min_foreground_alignment=min(x['alignment'] for x in meta.values()),counts=counts))
    project.cache=meta


def crop(a,origin,side,pad=0.,dtype=np.float32):
    lo=np.asarray(origin,dtype=int)
    end=lo+side
    start=np.maximum(0,lo)
    stop=np.minimum(end,a.shape)
    if np.any(stop<=start):
        raise ValueError('Patch outside full image')
    arr=np.full((side,)*3,pad,dtype=dtype)
    arr[tuple(map(slice,start-lo,stop-lo))]=a[tuple(map(slice,start,stop))]
    return arr


def sample(x,y,info,rng,foreground,side=128,augment=True):
    """Exactly the J3 random calls. All auxiliary targets follow the same transforms."""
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
    bits=crop(np.load(info['path'],mmap_mode='r',allow_pickle=False),origin,side,0,np.uint8)
    flip=(rng.random(3)<.5) if augment else np.zeros(3,bool)
    axes=tuple(np.flatnonzero(flip))
    if axes:
        full=np.flip(full,axes).copy()
        seg=np.flip(seg,axes).copy()
        bits=np.flip(bits,axes).copy()
    if augment:
        full*=float(rng.uniform(.9,1.1))
    valid=seg>=0
    if not valid.any() or not np.isfinite(seg).all():
        raise ValueError('No valid patch')
    fields={name:torch.from_numpy(((bits & bit)!=0) & valid) for name,bit in BITS.items()}
    fields['valid']=torch.from_numpy(valid)
    fields['dice']=torch.tensor(info['dice'],dtype=torch.float32)
    return torch.from_numpy(full),torch.from_numpy((seg==1).astype(np.uint8)),fields


def batch(project,k):
    rng=np.random.default_rng([2026,811,int(k)])
    keys=[project.train[int(rng.integers(len(project.train)))] for _ in range(2)]
    examples=[]
    for slot,key in enumerate(keys):
        if key not in project.cache:
            raise ValueError('Requested grid outside prepared training cache')
        x,y=load_arrays(project.dataset,key)
        examples.append(sample(x,y,project.cache[key],rng,slot==1))
    xx,yy,ann=zip(*examples)
    targets={name:torch.stack([item[name] for item in ann])[:,None] for name in (*BITS,'valid')}
    targets['dice']=torch.stack([item['dice'] for item in ann])
    return dict(data=torch.stack(xx)[:,None],target=torch.stack(yy)[:,None],
                targets=targets,keys=keys,step=k)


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
