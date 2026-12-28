"""J1. Conditional add/delete evidence in the student, never a teacher ensemble."""
import torch
from torch import nn
from torch.nn import functional as F

def _proj(ci,co):
    return nn.Sequential(nn.Conv3d(ci,co,1,bias=False),nn.GroupNorm(2,co),nn.SiLU())

class Edit(nn.Module):
    def __init__(self,half,full,eighth,risk=True):
        super().__init__()
        self.risk=risk
        self.ctx=_proj(eighth,12)
        # Orthogonal long-axis context on the 1/8 grid. No token sequences at full resolution.
        self.ax=nn.ModuleList([nn.Conv3d(12,12,k,padding=tuple(v//2 for v in k),
                            groups=12,bias=False) for k in [(9,1,1),(1,9,1),(1,1,9)]])
        self.low=_proj(half,12)
        self.mix=nn.Sequential(_proj(24,12),nn.Conv3d(12,12,3,padding=1,groups=12),
                               nn.SiLU(),nn.Conv3d(12,4,1))
        self.full=nn.Conv3d(full,4,1,bias=False)
        self.write=nn.Sequential(_proj(12,8),nn.Conv3d(8,8,3,padding=1,groups=8),
                                 nn.SiLU(),nn.Conv3d(8,3,1))
        nn.init.zeros_(self.write[-1].weight)
        with torch.no_grad():
            self.write[-1].bias.copy_(torch.tensor([-1.2,-1.2,0.0]))

    def forward(self,half,full,x,b,enc):
        def up(a,f):
            return F.interpolate(a,size=f.shape[2:],mode='trilinear',align_corners=False)
        c=self.ctx(enc)
        c=c+sum(op(c) for op in self.ax)/3.
        h=self.mix(torch.cat((self.low(half),up(c,half)),1))
        base=b.detach().float()
        p=base.sigmoid()
        # Both risk factors are inference-observable. GT distance is NEVER an input.
        support=F.max_pool3d(p,5,1,2)
        ct=x.float()
        shape=torch.cat((ct,ct-F.avg_pool3d(ct,3,1,1,count_include_pad=False),p,support),1)
        local=self.full(full)
        raw=self.write(torch.cat((local,up(h,full),shape.to(local.dtype)),1)).float()
        delta=decision(base,raw,support,self.risk)
        return delta,dict(raw=raw,base=base,edit=delta)

def decision(b,raw,support,risk=True):
    a,d,r=raw.sigmoid().split(1,1)
    # Reference utility for D*=.88; uncertainty margins are fixed design priors.
    ta=.44+.18*(1.-support) if risk else .5
    td=.56+.16*r.detach() if risk else .5
    def excess(q,t):
        return F.relu(q-t)/(1.-t)
    scale=(b.abs()+3.).clamp_max(12.)
    return scale*torch.where(b<=0,excess(a,ta),-excess(d,td))

def _avg(x,mask):
    axes=(1,2,3,4)
    return ((x*mask).sum(axes)/mask.sum(axes).clamp_min(1)).mean()

def edit_loss(details,y,valid,center):
    a,d,r=details['raw'].float().split(1,1)
    b=details['base']
    # Same inference-observable support defines a local decision set for BCE.
    # Retain low-weight distant regions for high-confidence errors.
    border=F.max_pool3d((b>0).float(),5,1,2)>0
    eligible=border | (b.abs()<=4)
    weights=(.005+.995*eligible.float())*valid.float()
    sel=b<=0
    bce=lambda pred,target:F.binary_cross_entropy_with_logits(pred,target.float(),reduction='none')
    l_add=_avg(bce(a,y),weights*sel)
    l_del=_avg(bce(d,~y),weights*(~sel))
    # Auxiliary radial support is a centerline-near lumen, not an isolated point.
    target=(F.max_pool3d(center.float(),3,1,1)>0)&y&valid
    neg=valid&~target&eligible
    l_sup=.5*(_avg(F.softplus(-r),target)+_avg(F.softplus(r),neg))
    loss=.4*(l_add+l_del)+.2*l_sup
    z=b+details['edit'].detach()
    stats=dict(add_bce=l_add.detach(),delete_bce=l_del.detach(),sleeve=l_sup.detach(),
               correction_added=((z>0)&sel&valid).float().sum(),correction_deleted=((z<=0)&~sel&valid).float().sum())
    return loss,stats
