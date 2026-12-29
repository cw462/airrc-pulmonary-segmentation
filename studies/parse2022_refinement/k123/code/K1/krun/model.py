"""K1. The original V path is immutable. Six output fields are aggregated
by nnU-Net alongside both original logits, then routed on the native grid.
Do not argmax these eight channels. See krun.inference.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ARMS=('K1',)
# Logit channels for the two proposal maps, two conditional foreground
# estimates and two risk maps. Frozen V supplies logits 0,1 separately.
FIELDS=('add','drop','q_add','q_drop','risk_add','risk_drop')


def conv(ci,co):
    return nn.Sequential(nn.Conv3d(ci,co,1,bias=False),nn.GroupNorm(4,co),nn.SiLU())


class Spatial(nn.Module):
    def __init__(self,c,d):
        super().__init__()
        self.ops=nn.Sequential(
            nn.Conv3d(c,c,3,dilation=d,padding=d,groups=c,bias=False),
            nn.GroupNorm(4,c),nn.SiLU(),conv(c,c))
    def forward(self,x):
        return x+self.ops(x)


def up2(x):
    """Separable exact 2x trilinear interpolation (align_corners=False).
    Elementwise and slice operations avoid a nondeterministic CUDA scatter.
    """
    for axis in (2,3,4):
        n=x.size(axis)
        prev=torch.cat((x.narrow(axis,0,1),x.narrow(axis,0,n-1)),axis)
        nxt=torch.cat((x.narrow(axis,1,n-1),x.narrow(axis,n-1,1)),axis)
        pair=torch.stack((x*.75+prev*.25,x*.75+nxt*.25),axis+1)
        x=pair.flatten(axis,axis+1)
    return x


class Verifier(nn.Module):
    def __init__(self,full,half):
        super().__init__()
        self.high=conv(full,8)
        self.mid=conv(half,12)
        self.context=nn.Sequential(conv(12+4,20),Spatial(20,1),Spatial(20,2),conv(20,8))
        self.fuse=nn.Sequential(conv(8+8+5,16),Spatial(16,1))
        self.output=nn.Conv3d(16,6,1)
        # Nonzero weights allow gradients into the entire trunk immediately.
        nn.init.normal_(self.output.weight,std=.012)
        with torch.no_grad():
            self.output.bias.copy_(torch.tensor([-2.,-2.,0.,0.,-1.,-2.]))

    def forward(self,x,full,half,z):
        # FP32 pool/contrast calculations are only over single-channel maps.
        ct=x.float()
        gap=(z[:,1:2].float()-z[:,0:1].float()).clamp(-20,20)
        p=torch.sigmoid(gap)
        uncertainty=4*p*(1-p)
        delta=ct-F.avg_pool3d(ct,3,1,1,count_include_pad=False)
        small=F.avg_pool3d(ct,2,2)
        large=small-F.avg_pool3d(small,5,1,2,count_include_pad=False)
        pooled=torch.cat((small,large,F.avg_pool3d(p,2,2),F.avg_pool3d(uncertainty,2,2)),1)
        mid=self.mid(half)
        low=self.context(torch.cat((mid,pooled.to(mid.dtype)),1))
        h=self.high(full)
        up=up2(low)
        features=torch.cat((ct,delta,gap/6,p,uncertainty),1)
        return self.output(self.fuse(torch.cat((h,up,features.to(h.dtype)),1)))


class Study(nn.Module):
    def __init__(self,core,arm='K1',checkpointing=True):
        super().__init__()
        if arm!='K1':raise ValueError('Expected K1')
        self.arm=arm
        self.core=core.eval().requires_grad_(False)
        d=core.decoder
        if len(d.decoder_blocks)!=5 or len(d.mask_heads)!=5 or d.mask_heads[-1].out_channels!=2:
            raise ValueError('Expect local five-stage binary VesMamba decoder')
        self.branch=Verifier(d.mask_heads[-1].in_channels-1,d.mask_heads[-2].in_channels-1)
        self.checkpointing=checkpointing
        self.deep_supervision=False
        self.train()

    @property
    def decoder(self):
        return self.core.decoder

    @property
    def deep_supervision(self):
        return self.core.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self,value):
        if value:raise ValueError('K1 requires deep_supervision=False')
        self.core.decoder.deep_supervision=False

    def train(self,mode=True):
        super().train(mode)
        self.core.eval()
        self.core.decoder.deep_supervision=False
        return self

    @torch.no_grad()
    def frozen(self,x):
        if x.ndim!=5 or x.shape[1]!=1 or self.core.training or self.deep_supervision:
            raise ValueError('K1 expects B1ZYX and eval-mode V')
        # Read the actual forward once. Never replace decoder blocks or gates.
        features={}
        handles=[]
        def capture(i):
            def store(module,inputs,out):
                if i in features or not torch.is_tensor(out):
                    raise ValueError('Unexpected decoder forward')
                features[i]=out.detach()
            return store
        try:
            for i in (3,4):
                handles.append(self.decoder.decoder_blocks[i].register_forward_hook(capture(i)))
            z=self.core(x)
        finally:
            for h in handles:h.remove()
        if (set(features)!={3,4} or not torch.is_tensor(z) or z.shape!=(len(x),2,*x.shape[2:])
            or features[4].shape[2:]!=x.shape[2:] or
            features[3].shape[2:]!=tuple(s//2 for s in x.shape[2:])):
            raise ValueError('Wrong frozen decoder interface')
        return features[4],features[3],z

    def forward(self,x):
        full,half,z=self.frozen(x)
        if self.training and self.checkpointing and torch.is_grad_enabled():
            logits=checkpoint(self.branch,x,full,half,z,use_reentrant=False,preserve_rng_state=False)
        else:
            logits=self.branch(x,full,half,z)
        # Keep anchor dtype unchanged. No threshold/decision is used by the loss.
        return torch.cat((z,logits.to(z.dtype)),1)

    def compact(self):
        return {k:v.detach() for k,v in self.branch.state_dict().items()}

    def restore(self,state):
        self.branch.load_state_dict(state,strict=True)


def optimizer_for(net):
    params=list(net.branch.parameters())
    if {id(p) for p in net.parameters() if p.requires_grad}!={id(p) for p in params}:
        raise RuntimeError('Unexpected unfrozen V parameters')
    return torch.optim.AdamW([dict(params=params,lr=2e-4,peak_lr=2e-4,name='verifier')],weight_decay=1e-4)


def set_lr(optimizer,step):
    if not 0<=step<10000:raise ValueError('Expected local step 0..9999')
    factor=(step+1)/250 if step<250 else .1+.45*(1.+math.cos(math.pi*(step+1-250)/9750.))
    for group in optimizer.param_groups:
        group['lr']=factor*group['peak_lr']
