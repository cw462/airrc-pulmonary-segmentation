"""CPU-only wiring exercise. The tabulated numbers are artificial and are never real scores."""
from pathlib import Path
import numpy as np
import torch
from . import profile
from .toy_ves import ToyVes


class Fixture(ToyVes):
    def forward(self,x):
        return super().forward(x)*.1+torch.cat([-x*2,x*2],1)


def line(mask):
    return np.array([(i,*np.argwhere(plane)[int(plane.sum())//2])
                     for i,plane in enumerate(mask) if plane.any()],dtype=int)


class Project:
    demo=True
    train=['sim_train_A','sim_train_B']
    vsha='synthetic-only-2026'
    fingerprint='demo-v1'
    device=torch.device('cpu')

    def __init__(self,args):
        self.core=Fixture((8,16,24,32,32,32)).eval()
        self.root=Path(args.out)
        self.val=[f'V{i:02d}' for i in range(1,17)]
        self.arm=args.arm
        i,j,k=np.indices((32,32,32))
        self.v=((j-15)**2+(k-15)**2<=16)&(i>2)&(i<29)
        self.gt=((j-14)**2+(k-15)**2<=16)&(i>2)&(i<29)
        self.ct=(self.gt*700-400).astype('f')
        self.sp=(1.1,.8,.7)
        if self.arm=='K2':
            box,a,ax,c=profile.geometry(self.v,self.sp,line)
            f=np.concatenate([p for sl,p in profile.features(self.ct[box],a,c,self.sp)])
            y=self.gt[box][tuple(c.T)]
            sk=profile.skeleton(self.gt,line)[box][tuple(c.T)]
            points=np.column_stack([f,y,sk]).astype('f')
            stats=[(self.gt&self.v).sum(),self.v.sum(),self.gt.sum(),len(c)]
            self.cache={k:(points,stats) for k in self.train}
        else:
            def stack(v):
                return torch.from_numpy(v)[None,None].repeat(2,1,1,1,1)
            self.x=stack(self.ct/500)+torch.randn(2,1,32,32,32)*.25
            self.y=stack(self.gt).float()
            self.axis=stack(profile.skeleton(self.gt,line))

    def loader(self,block):
        class Loader:
            def __next__(obj):
                if self.arm=='K2':
                    return profile.batch(self,block)
                return dict(data=self.x,target=self.y,keys=self.train,step=block,
                            valid=torch.ones_like(self.axis),axis=self.axis)
            def _finish(obj):
                pass
        return Loader()

    @torch.no_grad()
    def validate(self,net,step,verify_zero=False):
        net.deep_supervision=False
        if self.arm=='K2':
            m,stats=profile.refine(net.branch,self.ct,self.v,self.sp,line,self.device)
            if verify_zero:
                assert np.array_equal(m,self.v) and not stats['added']+stats['removed']
        else:
            out=net(self.x)
            if verify_zero:
                assert torch.equal(out,net.core(self.x))
            assert torch.isfinite(out).all()
        return [dict(case=k,dice=50+i*.1+step*.01,bdr80=45+i*.12,hd95=8.+.02*i,
                     cldice=44.,nsd=42.,tsens=55.,tprec=36.,fp_ml=1.,fn_ml=2.)
                for i,k in enumerate(self.val)]
