"""Tiny interface fixture. Synthetic tabulated numbers are NOT validation results."""
from pathlib import Path
import numpy as np
import torch
from . import wall, data
from .toy_ves import ToyVes
from .inference import refine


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
        self.props={'bbox_used_for_cropping':[[0,32]]*3}
        from types import SimpleNamespace as NS
        def reference(sk,sp,dr):
            return dict(branches=[dict(exclusion_reason='',edges=np.column_stack((np.arange(len(sk)-1),
                np.arange(1,len(sk)))),edge_lengths_mm=np.ones(len(sk)-1),length_mm=len(sk)-1)])
        case,_=data.pack(self.ct,self.gt,self.v,self.sp,NS(skeleton_coordinates=line,
                extract_reference_branches=reference),np.eye(3).ravel(),self.props,(0,1,2),self.v.shape)
        self.cache={key:dict(shape=self.v.shape,fg=data.foreground(self.gt),**case) for key in self.train}
        self.x=self.ct/500.+np.random.default_rng(77).normal(0,.16,self.gt.shape).astype('f')
        self.dataset=self
    def load_case(self,key):
        assert key in self.train
        return self.x[None],self.gt[None],self.props

    def loader(self,block):
        class Loader:
            def __next__(obj):
                return data.batch(self,block,side=32,count=1536)
            def _finish(obj):
                pass
        return Loader()

    @torch.no_grad()
    def validate(self,net,step,verify_zero=False):
        net.deep_supervision=False
        x=torch.from_numpy(self.x)[None,None]
        out=net(x)
        assert torch.equal(out[:,:2],net.core(x)) and torch.isfinite(out).all()
        mask,stats=refine(net,out[0],self.ct,self.v,self.sp,self.props,(0,1,2),line)
        if verify_zero:
            assert np.array_equal(mask,self.v) and not stats['added']+stats['removed']
        # Exercise the report contract separately from synthetic tube inference.
        return [dict(case=k,dice=50+i*.1+step*.01,bdr80=45+i*.12,hd95=8.+.02*i,hd_gt_to_pred=7.,hd_pred_to_gt=8.+.02*i,
                     cldice=44.,nsd=42.,tsens=55.,tprec=36.,fp_ml=1.,fn_ml=2.)
                for i,k in enumerate(self.val)]
