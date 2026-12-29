"""K2. All proposal geometry and inference variables depend ONLY on native CT and V90k."""
import json
import time
import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage as ndi
from .common import atomic, digest, write, table, signature

RADIUS = 1.60
OFFSETS = np.arange(-5,6,dtype=np.float32)*.8
N = len(OFFSETS)
FEATURES = N*3+6*2+4  # raw HU, HU relative to local core, V occupancy, orthogonal pairs, anchor + 3 scalars
ADD, REMOVE, VETO = .62, .32, .40
POINTS = 4096


def bounds(m,sp):
    if m.ndim!=3 or not m.any():
        raise ValueError('K2 needs a 3D non-empty prediction')
    out=[]
    for ax,s in enumerate(sp):
        ii=np.flatnonzero(m.any(axis=tuple(j for j in range(3) if j!=ax)))
        pad=int(np.ceil(8./s))+2
        out.append(slice(max(0,ii[0]-pad),min(m.shape[ax],ii[-1]+1+pad)))
    return tuple(out)


def skeleton(mask,extract):
    pts=np.asarray(extract(mask.copy()))
    if pts.ndim!=2 or pts.shape[1]!=3 or not len(pts) or not np.equal(pts,pts.astype(int)).all():
        raise ValueError('Expected skeleton_coordinates to return N by 3 integral ZYX')
    pts=pts.astype(int)
    if (pts<0).any() or (pts>=np.array(mask.shape)).any() or not mask[tuple(pts.T)].all():
        raise ValueError('Skeleton grid or axis error')
    result=np.zeros_like(mask,dtype=bool)
    result[tuple(pts.T)]=True
    return result


def geometry(v,spacing,extract):
    sp=np.asarray(spacing,dtype=np.float32)
    if sp.shape!=(3,) or not np.isfinite(sp).all() or not (sp>0).all():
        raise ValueError('Spacing must be a physical ZYX vector')
    box=bounds(v,sp)
    a=np.ascontiguousarray(v[box],dtype=bool)
    axis=skeleton(a,extract)
    # Voxel-centre distance to the opposite class on the original CT lattice.
    radii=np.floor((RADIUS+1.e-6)/sp).astype(int)
    offsets=np.indices(2*radii+1).reshape(3,-1).T-radii
    ball=np.linalg.norm(offsets*sp,axis=1).reshape(2*radii+1)<=RADIUS+1.e-6
    outside=ndi.binary_dilation(a,structure=ball)&~a
    inside=a&~ndi.binary_erosion(a,structure=ball,border_value=1)&~axis
    coords=np.stack(np.nonzero(inside|outside),1).astype(np.int32)
    return box,a,axis,coords


def features(ct,a,coords,spacing,chunk=32768):
    """Return point slices and N x FEATURES matrices, without materialising a dense feature map."""
    sp=np.asarray(spacing,dtype=np.float32)
    # Outward normal from a blurred occupancy gradient in physical coordinates.
    smooth=ndi.gaussian_filter(a.astype(np.float32),sigma=.85/sp,mode='nearest')
    hu=np.clip(ct.astype(np.float32),-1000.,1100.)/500.
    occ=a.astype(np.float32)
    for start in range(0,len(coords),chunk):
        sl=slice(start,start+chunk)
        p=coords[sl]
        idx=tuple(p.T)
        d=[]
        for j,s in enumerate(sp):
            lo=p.copy()
            hi=p.copy()
            lo[:,j]=np.maximum(0,p[:,j]-1)
            hi[:,j]=np.minimum(a.shape[j]-1,p[:,j]+1)
            d.append((smooth[tuple(lo.T)]-smooth[tuple(hi.T)])/(2*s))
        g=np.stack(d,axis=1)
        norm=np.linalg.norm(g,axis=1,keepdims=True)
        direction=g/np.maximum(norm,1.e-6)
        # No invented normal in nearly symmetric cross-sections.
        direction[norm[:,0]<1.e-5]=0.
        grid=p.astype('f')[:,:,None]+(direction/sp)[:,:,None]*OFFSETS
        def interp(x,q):
            return ndi.map_coordinates(x,q.transpose(1,0,2),order=1,mode='nearest',prefilter=False)
        line=interp(hu,grid)
        shape=interp(occ,grid)
        core=(line*shape).sum(1,keepdims=True)/shape.sum(1,keepdims=True).clip(.5)
        pairs=[]
        for r in (1.6,3.2):
            delta=(np.eye(3,dtype='f')*r/sp)[:,:,None]
            # Three unordered symmetric pairs reduce sensitivity to scan orientation.
            center=p.astype('f')[:,:,None]
            u=interp(hu,center+delta[:,:,0])
            w=interp(hu,center-delta[:,:,0])
            pairs.extend([np.sort((u+w)*.5,axis=1),np.sort(np.abs(u-w),axis=1)])
        f=np.concatenate([line,line-core,shape,*pairs,smooth[idx][:,None],norm,core,
                          occ[idx][:,None]],axis=1)
        if f.shape[1]!=FEATURES or not np.isfinite(f).all():
            raise ValueError('Bad CT profiles')
        yield sl,f.astype(np.float16)


class Wall(nn.Module):
    def __init__(self):
        super().__init__()
        self.line=nn.Sequential(nn.Conv1d(3,24,3,padding=1),nn.SiLU(),
                        nn.Conv1d(24,16,3,padding=1),nn.SiLU(),nn.Flatten())
        self.mix=nn.Sequential(nn.Linear(16*N+FEATURES-3*N,64),nn.LayerNorm(64),nn.SiLU(),
                       nn.Linear(64,32),nn.SiLU())
        self.write=nn.Linear(32,1)
        self.risk=nn.Linear(32,1)
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.write.bias)
        nn.init.constant_(self.risk.bias,-2.)

    def forward(self,f):
        prior=2*f[:,-1].float()-1
        h=self.line(f[:,:3*N].reshape(-1,3,N))
        h=self.mix(torch.cat([h,f[:,3*N:]],1))
        z=prior+6.*torch.tanh(self.write(h).flatten().float()/6.)
        return z,self.risk(h).flatten().float()


def loss(model,b,device):
    t=b['points'].to(device=device,dtype=torch.float32)
    stats=b['stats'].to(device=device,dtype=torch.float32)
    f,y,axis=t[:,:,:FEATURES],t[:,:,FEATURES],t[:,:,FEATURES+1]
    v=f[:,:,-1]
    logits,risk=model(f.reshape(-1,FEATURES))
    z=logits.view_as(v)
    risk=risk.view_as(v)
    bce=F.binary_cross_entropy_with_logits(z,y)
    # Approximate the expected full-case Dice from known TP, |V| and |Y|.
    # Use uniform points for unbiased totals. The ratio itself is a plug-in estimate.
    cut=torch.where(v.bool(),float(np.log(REMOVE/(1-REMOVE))),float(np.log(ADD/(1-ADD))))
    dq=((z-cut)/.55).sigmoid()-v
    tp,p,g,n=stats.unbind(1)
    dt=n*(dq*y).mean(1)
    dp=n*dq.mean(1)
    gain=(2.*(tp+dt)/(g+(p+dp).clamp_min(0))-2.*tp/(g+p)).mean()
    axis_loss=F.binary_cross_entropy_with_logits(risk,axis,pos_weight=risk.new_tensor(16.))
    protect=(F.softplus(1.5-z)*axis).sum()/axis.sum().clamp_min(1.)
    return bce-.35*gain,.12*axis_loss+.07*protect,dict(bce=bce.detach(),soft_gain=gain.detach(),
                       axis_loss=axis_loss.detach(),protect=protect.detach())


def prepare(project):
    from .native_cache import read_native
    t=time.monotonic()
    root=project.root/'profiles'
    root.mkdir(exist_ok=True)
    project.cache={}
    key=signature([project.source_id,project.protocol_id,digest(__file__)])
    for i,k in enumerate(project.train):
        p=root/f'T{i:02d}.npy'
        meta=p.with_suffix('.json')
        if not meta.exists():
            ct,gt,v,sp=read_native(project.native[k])
            box,a,axis,coords=geometry(v,sp,project.site.skeleton_coordinates)
            if not len(coords):
                raise ValueError('Empty K2 proposal band in training')
            target=gt[box]
            # Skeletonize the full GT, not the V bounding box.
            true_axis=skeleton(gt,project.site.skeleton_coordinates)[box]
            stats=[int((gt&v).sum()),int(v.sum()),int(gt.sum()),len(coords)]
            with atomic(p,binary=True) as file:
                np.lib.format.write_array_header_2_0(file,dict(descr=np.dtype('<f2').str,
                       fortran_order=False,shape=(len(coords),FEATURES+2)))
                for sl,f in features(ct[box],a,coords,sp):
                    loc=tuple(coords[sl].T)
                    file.write(np.column_stack([f,target[loc],true_axis[loc]]).astype('<f2').tobytes())
            write(meta,dict(key=key,stats=stats,sha=digest(p)))
            del ct,gt,v,a,axis,coords,target,true_axis
        rec=json.loads(meta.read_text())
        if rec['key']!=key or digest(p)!=rec['sha']:
            raise ValueError('Stale K2 training table')
        arr=np.load(p,mmap_mode='r',allow_pickle=False)
        if arr.shape!=(rec['stats'][-1],FEATURES+2) or arr.dtype!=np.float16:
            raise ValueError('Invalid training table shape')
        project.cache[k]=(arr,rec['stats'])
        print('K2 prepared',i+1,len(project.train),len(arr),flush=True)
    write(project.root/('cache_timing_%d.json'%time.time_ns()),
          dict(n=len(project.train),teacher_forwards=0,seconds=time.monotonic()-t))


def batch(project,k):
    rng=np.random.default_rng([2026,1921,k])
    keys=rng.choice(project.train,2,replace=False).tolist()
    rows=[]
    stats=[]
    for key in keys:
        a,s=project.cache[key]
        idx=rng.integers(0,len(a),POINTS)
        rows.append(a[np.sort(idx)])
        stats.append(s)
    return dict(keys=keys,step=k,points=torch.from_numpy(np.stack(rows)),stats=torch.tensor(stats))


@torch.no_grad()
def refine(model,ct,v,sp,extract,device):
    """No labels or case IDs accepted. Includes the exact zero-write identity pass."""
    if ct.shape!=v.shape or v.dtype!=bool:
        raise ValueError('Native CT/mask mismatch')
    box,a,axis,coords=geometry(v,sp,extract)
    keep=a.copy()
    add=np.zeros_like(keep)
    for sl,f in features(ct[box],a,coords,sp):
        x=torch.from_numpy(f).to(device,dtype=torch.float32)
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            z,risk=model(x)
        p=z.sigmoid().cpu().numpy()
        r=risk.sigmoid().cpu().numpy()
        if not (np.isfinite(p).all() and np.isfinite(r).all()):
            raise FloatingPointError('Invalid wall scores')
        idx=tuple(coords[sl].T)
        keep[idx]=a[idx]&~((p<REMOVE)&(r<VETO))
        add[idx]=~a[idx]&(p>ADD)
    # New voxels must touch a surviving V component (including via other accepted voxels).
    if add.any():
        keep=ndi.binary_propagation(keep,structure=np.ones((3,)*3,bool),mask=keep|add)
    if (axis&~keep).any():
        raise AssertionError('Predicted axis was altered')
    out=v.copy()
    out[box]=keep
    return out,dict(candidates=len(coords),added=int((keep&~a).sum()),removed=int((a&~keep).sum()),
                    protected=int(axis.sum()))


def post_native(project,net,folder,step,source=None):
    import SimpleITK as sitk
    from .native_cache import _aligned,_grid,_binary
    records=[]
    (folder/'masks').mkdir(exist_ok=True)
    for i,k in enumerate(project.val,1):
        path=folder/'masks'/f'{k}.nii.gz'
        ctimg=sitk.ReadImage(str(project.images/f'{k}_0000.nii.gz'))
        base=sitk.ReadImage(str((source or folder)/'masks'/path.name))
        _aligned(_grid(ctimg),_grid(base))
        ct=sitk.GetArrayViewFromImage(ctimg)
        v=sitk.GetArrayViewFromImage(base)
        _binary(v)
        if source is not None:
            original=sitk.ReadImage(str(project.root/'validation_00000'/'masks'/path.name))
            _aligned(_grid(base),_grid(original))
            if not np.array_equal(v,sitk.GetArrayViewFromImage(original)):
                raise RuntimeError(f'V replay mismatch on V{i:02d}')
            del original
        out,summary=refine(net.branch,ct,v.astype(bool),np.asarray(base.GetSpacing()[::-1]),
                           project.site.skeleton_coordinates,project.device)
        img=sitk.GetImageFromArray(out.astype('uint8'))
        img.CopyInformation(base)
        temp=path.with_name('.wall-'+path.name)
        sitk.WriteImage(img,str(temp),True)
        os.replace(temp,path)
        records.append(dict(case=f'V{i:02d}',step=step,**summary))
        del base,img,ctimg,ct,v,out
    table(project.root/f'wall_{step:05d}.csv',records)
