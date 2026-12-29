"""Two separate V90k-based systems, one frozen core per process."""
import math
import torch
from torch import nn
from .profile import Wall
from .prototype import Competing

ARMS=('K2','K3')


class Study(nn.Module):
    def __init__(self,core,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.core=core.requires_grad_(False).eval()
        self.deep_supervision=False
        if arm=='K2':
            self.branch=Wall()
        else:
            if len(self.decoder.decoder_blocks)!=5 or len(self.decoder.mask_heads)!=5:
                raise ValueError('Expected five V decoder stages')
            heads=self.decoder.mask_heads[-3:]
            if any(h.out_channels!=2 for h in heads):
                raise ValueError('Expected binary V heads')
            self.branch=Competing(*(int(h.in_channels)-1 for h in heads))
        self.train(True)

    @property
    def decoder(self):
        return self.core.decoder

    @property
    def deep_supervision(self):
        return self.core.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self,flag):
        if flag:
            raise ValueError('Only the full-resolution PA output is used in K2/K3')
        self.core.decoder.deep_supervision=False

    def train(self,mode=True):
        super().train(mode)
        self.core.eval()
        return self

    def forward(self,x,return_aux=False):
        if self.arm!='K3':
            raise RuntimeError('K2 requires the native mask and HU. Run V once then profile.refine.')
        if self.deep_supervision or x.ndim!=5 or x.shape[1]!=1:
            raise RuntimeError('Expected CT patches and a full-resolution V output')
        features=[]
        def capture(_,inputs,out):
            features.append(out.detach())
        hooks=[m.register_forward_hook(capture) for m in self.decoder.decoder_blocks[-3:]]
        try:
            with torch.no_grad():
                base=self.core(x)
        finally:
            for h in hooks:
                h.remove()
        if (len(features)!=3 or not torch.is_tensor(base) or base.shape!=(x.shape[0],2,*x.shape[2:])
           or any(tuple(x.shape[2:])!=tuple(n*s for n in f.shape[2:])
                  for s,f in zip((4,2,1),features))):
            raise RuntimeError('Incompatible local V decoder, verify pre-gate feature hooks')
        out,aux=self.branch(x,base,features)
        return (out,aux) if return_aux else out

    def compact(self):
        return self.branch.state_dict()

    def restore(self,state):
        self.branch.load_state_dict(state,strict=True)


def optimizer_for(model):
    lr=5.e-4 if model.arm=='K2' else 2.e-4
    group=dict(name='wall' if model.arm=='K2' else 'proto',params=list(model.branch.parameters()),
               peak_lr=lr,lr=lr)
    if any(p.requires_grad for p in model.core.parameters()):
        raise ValueError('V must be frozen')
    return torch.optim.AdamW([group],weight_decay=1.e-4)


def set_lr(opt,k):
    if not 0<=k<10000:
        raise ValueError(k)
    factor=(k+1)/250 if k<250 else .1+.45*(1.+math.cos(math.pi*(k+1-250)/9750.))
    for g in opt.param_groups:
        g['lr']=g['peak_lr']*factor
