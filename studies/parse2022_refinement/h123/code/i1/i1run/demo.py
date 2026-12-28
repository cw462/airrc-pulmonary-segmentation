"""CPU integration fixture only. Does not evaluate real vascular segmentation."""
from pathlib import Path
import numpy as np
import torch
from .toy_ves import ToyVes



class Project:
    demo=True
    train=['sim_train_A','sim_train_B']
    vsha='synthetic-only-2026'
    fingerprint='demo-v1'
    device=torch.device('cpu')

    def __init__(self,args):
        self.core=ToyVes((8,16,24,32,32,32)).eval()
        self.root=Path(args.out)
        self.val=[f'V{i:02d}' for i in range(1,17)]
        full=torch.randn(2,1,64,64,64)
        self.x=full[:,:,16:48,16:48,16:48].contiguous()
        self.wide=torch.nn.functional.avg_pool3d(full,2,2)
        self.y=(self.x>.4).long()
        self.center=np.array([[12,12,i] for i in range(2,22)],np.int32)
        self.y[:,:,12,12,2:22]=1

    def loader(self,block):
        class Loader:
            def __next__(obj):
                pts=self.center
                path=np.c_[pts,np.zeros(len(pts),np.int32)]
                ordered=[(pts,path,np.full(3,.8),np.ones((32,)*3,bool),{0:.81})]*2
                out=dict(data=self.x,wide=self.wide,target=[self.y],keys=self.train,ordered=ordered)
                return out
            def _finish(obj):
                pass
        return Loader()

    @torch.no_grad()
    def validate(self,net,step,verify_zero=False):
        net.deep_supervision=False
        net.core.decoder.deep_supervision=False
        out=net(self.x,self.wide)
        if verify_zero:
            assert torch.equal(out,net.core(self.x))
        assert torch.isfinite(out).all()
        # These arbitrary fixtures are for testing table logic only.
        return [dict(case=k,dice=50+i*.1+step*.01,bdr80=45+i*.12,hd95=8.+.02*i,
                     cldice=44.,nsd=42.,tsens=55.,tprec=36.,fp_ml=1.,fn_ml=2.)
                for i,k in enumerate(self.val)]
