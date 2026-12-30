"""Patient-balanced native patches and branch contributions."""
import torch
from torch.nn import functional as F
from m4_geometry import ctpath,distpath,corner
from m4_data import *

def box(x,origin,size,fill=0):
    origin=np.asarray(origin)
    start=np.maximum(0,origin)
    end=np.minimum(x.shape[-3:],origin+size)
    sl=tuple(map(slice,start,end))
    if (start==origin).all() and (end==origin+size).all():return x[(...,)+sl]
    a=np.full(x.shape[:-3]+(size,)*3,fill,dtype=x.dtype)
    if (end>start).all():
        a[(...,)+tuple(map(slice,start-origin,end-origin))]=x[(...,)+sl]
    return a

class Case:
    def __init__(self,tag,i,train=False):
        self.i,self.tag=i,tag
        self.ct=np.load(ctpath(i),mmap_mode='r')
        self.field=np.load(distpath(tag,i),mmap_mode='r')
        r=load_np(raw(i))
        d=load_np(poolfile(tag,i))
        self.shape=r['shape']
        self.lo,_=corner(self.shape,r['v'])
        self.bits=np.zeros(tuple(self.shape),dtype='u1')
        flags=self.bits.ravel()
        flags[r['v']]=1
        flags[d['fg']]|=2
        self.idx=d['idx']
        self.coords=xyz(d['idx'],self.shape).astype('i')
        if not train:return
        self.eligible=np.flatnonzero(d['enabled'])
        self.tp=d['tp'];self.den=d['den']
        flags[r['y']]|=4
        flags[r['line']]|=8
        flags[d['idx'][d['base']&d['enabled']]]|=16
        flags[d['idx'][~d['base']]]|=32
        flags[d['idx'][d['risk']]]|=64
        self.pos=xyz(r['point'],self.shape).astype('i')
        self.owner=r['owner']
        self.edge=r['edge']
        self.cov=d['cov'];self.weight=d['weight']

    def patch(self,center):
        origin=center-48
        # Step-4 samples represent the centres of 4x4x4 voxel cells.
        ct=box(self.ct,origin-self.lo,96,-1000)
        bits=box(self.bits,origin,96)
        dist=box(self.field,origin//4,24,240)
        return ct,bits,dist

    def sample(self,rng):
        center=self.coords[rng.choice(self.eligible)]
        center=(center+rng.integers(-10,11,size=3))//4*4
        patch=self.patch(center)
        start=center-16
        # Full edge-length denominators and unedited coverage are case-level.
        p=self.pos
        hit=(p[:,0]>=start[0])&(p[:,0]<start[0]+32)
        for k in (1,2):hit&=(p[:,k]>=start[k])&(p[:,k]<start[k]+32)
        idx=np.flatnonzero(hit)
        edge=np.zeros((32,)*3,'f')
        group=np.zeros((32,)*3,'i')
        cov=np.zeros(128,'f')
        weight=np.zeros(128,'f')
        if len(idx):
            ids=self.owner[idx]
            # At shared endpoints retain the highest-priority branch in the local loss.
            order=self.weight[ids].argsort(kind='stable')
            idx=idx[order]
            uniq,inv=np.unique(self.owner[idx],return_inverse=True)
            if len(uniq)>=128:raise ValueError('branch slot count exceeded')
            n=len(uniq)+1
            cov[1:n]=self.cov[uniq]
            weight[1:n]=self.weight[uniq]
            at=tuple((p[idx]-start).T)
            group[at]=inv+1
            edge[at]=self.edge[idx]
        return (*patch,edge,group,cov,weight,self.tp,self.den)

def make_batch(cases,seed,batch=2):
    rng=np.random.default_rng(seed)
    return [np.stack(a) for a in zip(*(cases[k].sample(rng) for k in rng.integers(len(cases),size=batch)))]

def inputs(arr):
    def tensor(x):return torch.as_tensor(x,device='cuda')
    ct,bits,dist=map(tensor,arr[:3])
    crop=(slice(None),slice(32,64),slice(32,64),slice(32,64))
    batch={}
    if len(arr)>3:
        target=bits[crop]
        for j,k in enumerate(('base','gt','line','drop','add','risk'),1):
            batch[k]=((target & (1<<j))!=0).float()
        for k,v in zip(('edge','group','coverage','weight','tp','den'),arr[3:]):
            batch[k]=tensor(v)
    ct=ct.unsqueeze(1).float()/500
    v=(bits.unsqueeze(1)&1).float()
    b=((bits.unsqueeze(1)&2)!=0).float()
    size=b.sum((2,3,4),keepdim=True).clamp_min(1)
    mu=(ct*b).sum((2,3,4),keepdim=True)/size
    var=(ct.square()*b).sum((2,3,4),keepdim=True)/size-mu.square()
    relative=((ct-mu)/var.clamp_min(.0256).sqrt()).clamp(-4,4)
    x=torch.cat((ct,relative,v,b),dim=1)
    d=dist.float()/240.
    def channels(x,grid):
        a=F.interpolate(grid,size=(48,)*3,mode='trilinear',align_corners=False)
        sdf=a[:,0:1]*(2*x[:,3:4]-1)
        return torch.cat((x,sdf,a[:,1:]),1)
    fine=channels(x[:,:,24:72,24:72,24:72],d[:,:,6:18,6:18,6:18])
    coarse=channels(F.avg_pool3d(x,2),d)
    return fine,coarse,batch
