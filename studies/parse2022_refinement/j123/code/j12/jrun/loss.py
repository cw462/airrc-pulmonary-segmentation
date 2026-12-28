"""Joint training objectives. Full-branch credit is local to TRAINING patients only."""
import numpy as np
import torch
from torch.nn import functional as F
from .edit import edit_loss
from .tube import tube_loss

AX=(1,2,3,4)

def base_loss(z,y,valid):
    p=z.sigmoid()*valid
    dice=1.-(2.*(p*y).sum(AX)+1.)/(p.sum(AX)+y.sum(AX)+1.)
    ce=F.binary_cross_entropy_with_logits(z,y.float(),reduction='none')
    bce=(ce*valid).sum(AX)/valid.sum(AX).clamp_min(1)
    return dice.mean(),bce.mean()


def branch_loss(z,arc):
    """Counterfactual: substitute visible points into a cached whole teacher branch.

    The forward hit is hard at 0, the backward gradient uses a temperature-.75
    sigmoid. The hinge on the point logits remains differentiable in deep misses.
    """
    xyz,group,coeff,old,cov=arc
    if not len(xyz):
        nil=z.new_zeros(())
        return nil,nil,nil
    def ten(x,kind=torch.float32):
        return torch.as_tensor(x,device=z.device,dtype=kind)
    i=ten(group,torch.long)
    points=z[tuple(ten(xyz,torch.long).T)].float()
    a=ten(coeff)
    c=ten(cov)
    h=ten(old)
    def accumulate(v):
        return c.new_zeros(len(c)).scatter_add(0,i,a*v)
    soft=(points/.75).sigmoid()
    straight=(points>0).float()+(soft-soft.detach())
    revised=c+accumulate(straight-h)
    # Bound the influence of a large crop with many already-covered segments.
    w=torch.where(c>=.8,torch.ones_like(c),.35*(c>=.65).float())
    deficit=F.relu(.82-revised)
    active=(deficit.detach()>0).float()
    missed=accumulate(F.relu(.5-points))
    term=(w*(deficit+.15*active*missed)).sum()/(w>0).sum().clamp_min(1)
    return term,((c>=.8)&(revised.detach()<.8-1.e-6)).sum().float(),(active*(w>0)).sum()


@torch.no_grad()
def strata(y,valid):
    # Exact Euclidean two-voxel ball. Restrict "far" negatives to interior cells.
    def two(seed):
        q=F.max_pool3d(seed.float(),3,1,1)
        for axis in (2,3,4):
            for n in (-2,2):
                z=torch.roll(seed,n,axis)
                z.narrow(axis,0 if n>0 else z.size(axis)-2,2).fill_(False)
                q=torch.maximum(q,z.float())
        return q>0
    near=two(y)
    beyond=valid&~y&~near&~two(~valid)
    for axis in (2,3,4):
        for i in (0,beyond.shape[axis]-2):
            beyond.narrow(axis,i,2).fill_(False)
    return valid&~y&near,beyond


def rank_loss(z,y,valid):
    """One worst voxel per 4^3 cell. Pair errors of opposite sign in the same crop."""
    near,far=strata(y,valid)
    def worst(score,mask):
        local=F.max_pool3d(score.masked_fill(~mask,-1.e6),4,4,ceil_mode=True).flatten(1)
        return local.topk(min(local.shape[1],128),dim=1).values
    pos=worst(-z,y)
    def pair(neg):
        keep=(neg> -5.e5)&(pos> -5.e5)
        cost=F.softplus(.5+pos+neg)
        return ((cost*keep).sum(1)/keep.sum(1).clamp_min(1)).mean()
    a,b=pair(worst(z,near)),pair(worst(z,far))
    return .5*(a+b),a,b


def refine_loss(outputs,aux,labels,ordered,step):
    logits=outputs[0] if isinstance(outputs,(list,tuple)) else outputs
    z=logits[:,1:2].float()-logits[:,:1].float()
    if z.shape!=labels.shape or len(ordered)!=len(z) or step<0:
        raise ValueError("Unmatched local target or wrong step")
    valid=torch.as_tensor(np.stack([o[0] for o in ordered]),device=z.device,dtype=torch.bool)[:,None]
    valid=valid&((labels==0)|(labels==1))
    if valid.shape!=z.shape: raise ValueError('Validity mask must match native patch')
    y=valid&(labels==1)
    dice,ce=base_loss(z,y,valid)
    base=dice+.25*ce
    stats=dict(soft_dice_loss=dice.detach(),bce=ce.detach())
    arm=aux['arm']
    if arm=='Vmatch':
        return base,base.new_zeros(()),stats
    center=torch.zeros_like(valid)
    terms=[]
    for j,(_,pts,arc) in enumerate(ordered):
        if len(pts):
            idx=(j,0,*torch.as_tensor(pts,dtype=torch.long,device=z.device).T)
            center[idx]=y[idx]
        terms.append(torch.stack(branch_loss(z[j,0],arc)))
    path,flips,at_risk=torch.stack(terms).mean(0)
    rank,rnear,rfar=rank_loss(z,y,valid)
    if arm.startswith('J1'):
        extra,log=edit_loss(aux['detail'],y,valid,center)
        alpha=.035
    elif arm.startswith('J2'):
        extra,log=tube_loss(aux['detail'],y,valid,center,aux['teacher'])
        alpha=.02
    else:
        raise ValueError(arm)
    warm=min((step+1)/1000.,1.)
    lam=0. if arm.endswith('noPath') else .04
    guard=warm*(alpha*extra+lam*path+.005*rank)
    stats.update(log)
    stats.update(aux_loss=extra.detach(),path=path.detach(),proxy_lost=flips.detach(),
                 proxy_under82=at_risk.detach(),rank_near=rnear.detach(),rank_far=rfar.detach())
    return base,guard,stats
