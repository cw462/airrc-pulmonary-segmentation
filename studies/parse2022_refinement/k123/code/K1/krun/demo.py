"""CPU integration fixture only. Does not evaluate real vascular segmentation."""
from pathlib import Path
import numpy as np
import torch
from .toy_ves import ToyVes



class Project:
    demo=True
    train=['sim_train_A','sim_train_B']
    vsha='synthetic-only-2026'
    cache_id='synthetic'
    fingerprint='demo-v1'
    device=torch.device('cpu')

    def __init__(self,args):
        self.core=ToyVes((8,16,24,32,32,32)).eval()
        self.root=Path(args.out)
        self.val=[f'V{i:02d}' for i in range(1,17)]
        full=torch.randn(2,1,64,64,64)
        self.x=full[:,:,16:48,16:48,16:48].contiguous()
        self.arm=args.arm
        self.y=(self.x>.4).long()
        self.center=np.array([[12,12,i] for i in range(2,22)],np.int32)
        self.y[:,:,12,12,2:22]=1

    def loader(self,block):
        class Loader:
            def __next__(obj):
                v=(self.x>.52)
                add=self.y.bool()&~v
                drop=v&(self.x<1.)
                t=dict(valid=torch.ones_like(v),v=v,add=add,drop=drop,
                       center=self.y.bool()&(self.x>1.5),far=self.x<-.5,dice=torch.tensor([.85,.90]))
                t['far'] &= ~self.y.bool()
                return dict(data=self.x,target=self.y,keys=self.train,targets=t,step=block)
            def _finish(obj):
                pass
        return Loader()

    @torch.no_grad()
    def validate(self,net,step,verify_zero=False):
        net.deep_supervision=False
        net.core.decoder.deep_supervision=False
        out=net(self.x)
        if verify_zero:
            assert torch.equal(out[:,:2],net.core(self.x))
        assert torch.isfinite(out).all()
        # These arbitrary fixtures are for testing table logic only.
        return [dict(case=k,dice=50+i*.1+step*.01,bdr80=45+i*.12,hd95=8.+.02*i,
                     cldice=44.,nsd=42.,tsens=55.,tprec=36.,fp_ml=1.,fn_ml=2.)
                for i,k in enumerate(self.val)]
