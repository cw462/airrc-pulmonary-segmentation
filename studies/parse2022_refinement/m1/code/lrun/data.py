"""Native V/CT profiles plus train-only labels. Sample with the Vmatch patch stream."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from . import native_cache, wall

from .common import atomic, check_split, digest, signature, write

SPACING=(.8,)*3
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


def native_to_grid(coords_global, props, transpose, shape):
    """Native ZYX centres to fractional *preprocessed* ZYX, before cropping a patch.

    nnU-Net crop bounds are already transposed. Use actual integer resampling
    sizes to invert projection() before rounding, including its half-voxel term.
    """
    order = tuple(int(i) for i in transpose)
    box = np.asarray(props['bbox_used_for_cropping'], dtype=np.float64)
    dst = np.asarray(shape, dtype=np.float64)
    q = np.asarray(coords_global)
    _check(sorted(order) == [0,1,2] and q.ndim == 2 and q.shape[1] == 3,
           'Expected native ZYX points and a permutation')
    _check(box.shape == (3,2) and (box[:,1] > box[:,0]).all() and
           dst.shape == (3,) and (dst > 0).all(), 'Invalid crop or destination')
    dims = box[:,1] - box[:,0]
    pos = (q[:,order] - box[:,0] + .5) * dst / dims - .5
    _check(np.isfinite(pos).all(), 'Invalid projected positions')
    return np.ascontiguousarray(pos, dtype=np.float32)


def _alignment(gt, mapping, y):
    _check(all(((a==1)|(a==0)|(a==-1)).all() for a in y), 'Invalid training labels')
    projected = project_native(gt, mapping)
    target = y == 1
    _check(target.any(), 'Empty preprocessed training mask')
    align = 2.*np.count_nonzero(target & projected) / (target.sum() + projected.sum())
    _check(align >= MIN_ALIGNMENT,
           f'Preprocessed vs native GT Dice {align:.6f} < {MIN_ALIGNMENT}. Check mask identity, crop and transpose')
    return float(align)


# Point columns 0:49 profile, 49 predicted axis, 50:55 train labels,
# 55 signed V distance, 56 tip support, 57 directional surface exposure label.
# Only [0:50,55:57], interpolated network features and label-free graph reach the model.
GRAPH_FIELDS=('x','orient','path','mass','labels')
ARRAYS=('points','xyz','node','strata',*GRAPH_FIELDS)
SHARES=np.array([.30,.20,.20,.15,.15],dtype=np.float64)

def pack(ct,gt,v,spacing,site,direction,props,transpose,shape):
    from . import proposals,targets,surface
    box,a,axis,coords,tip,item=proposals.build(ct,v,spacing,site.skeleton_coordinates)
    full=coords+np.asarray([s.start for s in box],np.int32)
    xyz=native_to_grid(full,props,transpose,shape)
    tail,drop,branch,limit=targets.training(site,gt,v,spacing,direction,full,item)
    lab=wall.targets(gt,v,spacing,site.skeleton_coordinates,box,coords)
    inside=a[tuple(coords.T)]
    ids=item['node'][inside]
    mass=item['mass']
    g={k:item[k] for k in ('x','path','orient','mass')}
    purities=[np.bincount(ids,weights=lab[inside,j],minlength=len(mass))/mass for j in (0,2)]
    g['labels']=np.column_stack([*purities,drop,branch]).astype(np.float32)
    select=np.flatnonzero(((xyz>=-.5)&(xyz<np.asarray(shape)-.5)).all(1))
    _check(len(select)>0,'No native proposals inside nnU-Net crop')
    if transpose[0]!=0:
        select=select[np.argsort(xyz[select,0],kind='stable')]
    coords=coords[select]
    xyz=xyz[select]
    node=item['node'][select]
    out=np.empty((len(coords),58),np.float16)
    out[:,49]=axis[tuple(coords.T)]
    out[:,50:55]=lab[select]
    out[:,55]=surface.signed_native(a,coords,spacing)
    out[:,56]=tip[select]
    out[:,57]=tail[select]
    for sl,f in wall.features(ct[box],a,coords,spacing):
        out[sl,:49]=f
    y=out[:,50].astype(bool)
    old=out[:,48].astype(bool)
    risky=(~y)&(~old)&((out[:,52]>.5)|(out[:,56]>0))
    near=lab[select,4]<=1.600001
    strata=np.stack((y&~old,~y&old,risky,near),1).astype(np.uint8)
    return dict(points=out,xyz=xyz,node=node,strata=strata,**g),limit

def encode(paths,site,y,props,transpose):
    import SimpleITK as sitk
    reader=sitk.ImageFileReader()
    reader.SetFileName(str(paths[0]))
    reader.ReadImageInformation()
    mapping=projection(_geo(reader),props,transpose,y.shape)
    ct,gt,v,sp=native_cache.read_native(paths)
    align=_alignment(gt,mapping,y)
    data,threshold=pack(ct,gt,v,sp,site,reader.GetDirection(),props,transpose,y.shape)
    return data,align,threshold

def _prepare_case(project,key,root):
    from . import graph,proposals,targets,pathway,surface
    paths=project.native[key]
    transpose=tuple(int(i) for i in project.v.PLANS.transpose_forward)
    stamp=signature([project.input_id,project.protocol_id,key,transpose,
                   [(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths],
                   digest(__file__),*[digest(m.__file__) for m in
                                      (wall,native_cache,graph,proposals,targets,pathway,surface)]])
    loc={k:root/f'{stamp}_{k}.npy' for k in ARRAYS}
    meta=root/f'{stamp}.json'
    _,y,props=_arrays(project.dataset,key)
    built=not meta.is_file()
    if built:
        arrays,alignment,threshold=encode(paths,project.site,y,props,transpose)
        for name,p in loc.items():
            with atomic(p,binary=True) as f:np.save(f,arrays[name],allow_pickle=False)
        write(meta,dict(stamp=stamp,shape=y.shape,alignment=alignment,n=len(arrays['points']),
                        g=len(arrays['mass']),hd95=threshold,
                        hashes={name:digest(p) for name,p in loc.items()}))
        del arrays
    info=json.loads(meta.read_text(encoding='utf-8'))
    _check(info['stamp']==stamp and list(y.shape)==info['shape']
           and info['alignment']>=MIN_ALIGNMENT and info['n']>0 and info['g']>0,'Stale M1 cache')
    n,g=info['n'],info['g']
    spec=dict(points=((n,58),np.float16),xyz=((n,3),np.float32),node=((n,),np.int32),
              strata=((n,4),np.uint8),mass=((g,),np.float32),x=((g,graph.DIM),np.float32),
              labels=((g,4),np.float32),path=((g,2,4),np.int64),orient=((g,16),np.float32))
    out={}
    for name,p in loc.items():
        _check(p.is_file() and (built or digest(p)==info['hashes'][name]),
               f'Corrupt M1 cache for {key}. Use a fresh M1 output directory.')
        arr=np.load(p,mmap_mode='r',allow_pickle=False)
        _check((arr.shape,arr.dtype)==spec[name],'Bad M1 native cache layout')
        out[name]=arr
    _check(np.isfinite(out['labels']).all() and np.all((out['labels']>=0)&(out['labels']<=1))
           and out['node'].min()>=0 and out['node'].max()<g and out['path'].min()>=-1
           and out['path'].max()<g and np.all(np.diff(out['xyz'][:,0])>=0),'Bad graph or point order')
    return dict(**info,**out,fg=foreground(y==1)),built

def prepare(project):
    start = time.monotonic()
    train, _ = check_split(project.v.SPLIT)
    _check(list(project.train) == train and set(project.native) == set(train),
           'Expected only train64 native input')
    root = Path(project.root) / 'train_cache'
    root.mkdir(parents=True, exist_ok=True)
    cache, built = {}, 0
    for i, key in enumerate(train, 1):
        item, new = _prepare_case(project, key, root)
        cache[key] = item
        built += int(new)
        print('M1 train projection', i, '/', len(train), item['n'], 'points, GT alignment',
              round(item['alignment'],5), flush=True)
        write(root.parent/'cache_status.json', dict(done=i,built=built,seconds=time.monotonic()-start))
    write(root.parent/('cache_timing_%d.json' % time.time_ns()), dict(
        n=len(train), newly_built=built, teacher_forwards=0, seconds=time.monotonic()-start,
        min_foreground_alignment=min(x['alignment'] for x in cache.values()),
        n_points=sum(x['n'] for x in cache.values())))
    project.cache = cache


def draw(pool,flags,rng,count):
    """Stratified draw with replacement. Return 1/(N * mixture_probability)."""
    n=len(pool)
    if n==0 or count<=0:raise ValueError('Empty draw')
    lengths=np.rint(count*SHARES).astype(int)
    lengths[0]=count-int(lengths[1:].sum())
    members=[np.flatnonzero(flags[:,j]) for j in range(4)]
    for i,g in enumerate(members,1):
        if not len(g):
            lengths[0]+=lengths[i]
            lengths[i]=0
    if lengths[0]<1:
        lengths[:]=0
        lengths[0]=count
    chosen=[rng.integers(0,n,size=lengths[0])]
    for i,g in enumerate(members,1):
        if lengths[i]:chosen.append(rng.choice(g,size=lengths[i],replace=True))
    ix=np.sort(np.concatenate(chosen))
    mix=np.full(len(ix),lengths[0]/n,dtype=np.float64)
    for i,g in enumerate(members,1):
        if lengths[i]:mix+=flags[ix,i-1].astype(float)*lengths[i]/len(g)
    return pool[ix],(count/(mix*n)).astype(np.float32)

def _sample_points(info,origin,side,axes,point_rng,count):
    xyz=info['xyz']
    lo=np.asarray(origin,np.float32)-.5
    hi=lo+side
    z=xyz[:,0]
    start,end=z.searchsorted(lo[0]),z.searchsorted(hi[0])
    slab=xyz[start:end]
    valid=((slab[:,1]>=lo[1])&(slab[:,1]<hi[1])&(slab[:,2]>=lo[2])&(slab[:,2]<hi[2]))
    pool=np.flatnonzero(valid)+start
    rows=np.zeros((count,58),np.float32)
    pos=np.zeros((count,3),np.float32)
    ids=np.zeros(count,np.int64)
    weights=np.zeros(count,np.float32)
    if len(pool):
        pick,weights=draw(pool,info['strata'][pool],point_rng,count)
        rows[:]=info['points'][pick]
        ids[:]=info['node'][pick]
        pos[:]=xyz[pick]-origin
        if axes:pos[:,axes]=side-1-pos[:,axes]
    return rows,pos,weights>0,ids,weights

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


def sample(x,y,info,rng,foreground,point_rng,side=128,augment=True,count=4096):
    """Exactly the J3 random calls. All auxiliary targets follow the same transforms."""
    if count<1 or side<1 or side%2 or x.shape!=y.shape or not np.array_equal(info['shape'],x.shape):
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

    flip=(rng.random(3)<.5) if augment else np.zeros(3,bool)
    axes=tuple(np.flatnonzero(flip))
    if axes:
        full=np.flip(full,axes).copy()
    if augment:
        full*=float(rng.uniform(.9,1.1))
    return (full, *_sample_points(info, origin, side, axes, point_rng, count))


def batch(project,k,side=128,count=4096):
    rng=np.random.default_rng([2026,811,int(k)])
    keys=[project.train[int(rng.integers(len(project.train)))] for _ in range(2)]
    examples=[]
    for slot,key in enumerate(keys):
        if key not in project.cache:
            raise ValueError('Requested grid outside prepared training cache')
        x,y=load_arrays(project.dataset,key)
        point_rng=np.random.default_rng([2026,812,int(k),slot])
        examples.append(sample(x,y,project.cache[key],rng,slot==1,point_rng,side=side,count=count))
    xx,points,xyz,valid,node,weights=map(np.stack, zip(*examples))
    graphs=[{f:np.array(project.cache[key][f],copy=True) for f in GRAPH_FIELDS} for key in keys]
    return dict(data=xx[:,None],graphs=graphs,node=node,weights=weights,points=points,xyz=xyz,valid=valid,keys=keys,step=k)


class Loader:
    """One CPU prefetcher. Draws depend only on absolute successful step."""
    def __init__(self,project,block):
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.project=project
        self.sample=batch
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
