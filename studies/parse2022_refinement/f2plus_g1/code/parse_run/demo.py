"""CPU integration fixture only. Does not evaluate real vascular segmentation."""
from pathlib import Path
import numpy as np
import torch
from .toy_ves import ToyVes
from .hard import HardCache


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
        self.cache=HardCache(self.root/'toy_cache',self.train,self.fingerprint)
        self.x=torch.randn(2,1,24,24,24)
        self.y=(self.x>.4).long()
        self.center=np.array([[12,12,i] for i in range(2,22)],np.int32)
        self.y[:,:,12,12,2:22]=1

    def prepare(self,arm):
        if arm=='G1':
            for i,k in enumerate(self.train):
                m=self.y[i,0].numpy().copy()
                m[0:3]=1-m[0:3]
                self.cache.add(k,m,self.y[i,0].numpy())

    def loader(self,arm,block):
        class Loader:
            def __next__(obj):
                pts=self.center
                path=np.c_[pts,np.zeros(len(pts),np.int32)]
                ordered=[(pts,path,np.full(3,.8),np.ones((24,)*3,bool))]*2
                out=dict(data=self.x,target=[self.y],keys=self.train,ordered=ordered)
                if arm=='G1':
                    key='fn' if block else 'fp'
                    if self.cache.sample(self.train[0],key,np.random.default_rng(block)) is None:
                        raise RuntimeError('Empty demo cache')
                    out.update(hard_code=1+block,hard_index=block,hard_slot=0)
                return out
            def _finish(obj):
                pass
        return Loader()

    @torch.no_grad()
    def validate(self,net,arm,step,verify_zero=False):
        net.deep_supervision=False
        out=net(self.x)
        if verify_zero:
            assert torch.equal(out,net.core(self.x))
        assert torch.isfinite(out).all()
        # These arbitrary fixtures are for testing table logic only.
        return [dict(case=k,dice=50+i*.1+step*.01,bdr80=45+i*.12,hd95=8.+.02*i,
                     cldice=44.,nsd=42.,tsens=55.,tprec=36.,fp_ml=1.,fn_ml=2.)
                for i,k in enumerate(self.val)]
