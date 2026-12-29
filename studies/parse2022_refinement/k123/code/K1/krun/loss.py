"""Candidate learning and risk supervision. No hard acceptance mask in backprop."""
import torch
from torch.nn import functional as F


def _mean(loss,mask):
    # Average within a patient first. Don't penalize a patient with empty support.
    n=mask.sum((1,2,3,4),dtype=torch.float32)
    s=(loss*mask).sum((1,2,3,4))
    return (s/n.clamp_min(1)).sum()/(n>0).sum().clamp_min(1)


def _block_error(error,mask):
    # Physical 6.4 mm pooling in the 0.8 mm training grid. Native inference
    # additionally respects connected components and the actual image spacing.
    def total(x):
        b,c,z,y,w=x.shape
        return x.reshape(b,c,z//8,8,y//8,8,w//8,8).sum((3,5,7))
    n=total(mask.float())
    residual=total(error*mask)/n.clamp_min(1.)
    return _mean(residual.square(),n>0)


def refine_loss(out,y,t):
    if out.shape[1]!=8 or out.shape[2:]!=y.shape[2:] or y.shape[1]!=1:
        raise ValueError('Expected eight fields aligned with target')
    valid=t['valid']
    v=t['v']
    y=y.bool()
    d=t['dice'].reshape(-1,1,1,1,1).float()
    if not ((d>0)&(d<=1)).all() or (v&t['add']).any() or (t['drop']&~v).any():
        raise ValueError('Invalid cached supervision')
    if (t['center']&~y&valid).any() or (t['far']&y&valid).any():
        raise ValueError('GT, center and physical distance targets disagree')
    # Teacher support, hard negatives near the *prediction* and global anchors.
    border=F.max_pool3d(v.float(),3,1,1)>0
    stats={}
    base=out[:,2:3].float().sum()*0
    guard=base
    for j,key in enumerate(('add','drop')):
        side=valid & (~v if j==0 else v)
        cand=t[key]&side
        other=side&~cand
        local=other&border if j==0 else other
        a,q,r=[out[:,i+j:i+j+1].float() for i in (2,4,6)]
        # Balanced positive/negative proposal loss, with near and global negatives.
        lp=_mean(F.softplus(-a),cand)+.70*_mean(F.softplus(a),local)+.30*_mean(F.softplus(a),other)
        sign=1 if j==0 else -1
        u=sign*(2*q.sigmoid()-d)
        target=sign*(2*y.float()-d)
        residual=u-target
        # Utility = per-voxel Dice numerator change. Brier term and mean block utility.
        voxel=residual.square()*.25
        lu=_mean(voxel,cand)+.20*_mean(voxel,local)+.05*_mean(voxel,other)
        lb=_block_error(residual,cand)
        # A false rejection costs max(target,0); a false acceptance costs
        # max(-target,0). Both depend on that training patient's Dice.
        act=(u/.20).sigmoid()
        regret=_mean(target.relu()*(1-act)+(-target).relu()*act,cand)
        risk=t['far'] if j==0 else t['center']
        lr=F.binary_cross_entropy_with_logits(r,risk.float(),reduction='none')
        damage=_mean(lr,cand)+.20*_mean(lr,local)+.05*_mean(lr,other)
        # Explicit center protection even if rare in a contracted reference.
        if j==1:
            damage=damage+.10*_mean(F.softplus(-r),side&risk)
        base=base+.5*(lp+2.*lu)
        guard=guard+.5*(.30*lb+.25*regret+(.40 if j==0 else .60)*damage)
        stats.update({key+'_proposal':lp.detach(),key+'_utility':lu.detach(),
                      key+'_regret':regret.detach(),key+'_block':lb.detach(),key+'_risk':damage.detach(),
                      key+'_support':cand.sum(),key+'_active':((a>=0)&side).sum()})
    return base,guard,stats
