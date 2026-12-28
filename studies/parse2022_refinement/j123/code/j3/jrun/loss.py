"""J3 and Vmatch share an identical native foreground loss."""
import numpy as np
import torch
from torch.nn import functional as F

AX=(1,2,3,4)

def base_loss(z,y,valid):
    p=z.sigmoid()*valid
    dice=1.-(2.*(p*y).sum(AX)+1.)/(p.sum(AX)+y.sum(AX)+1.)
    ce=F.binary_cross_entropy_with_logits(z,y.float(),reduction='none')
    bce=(ce*valid).sum(AX)/valid.sum(AX).clamp_min(1)
    return dice.mean(),bce.mean()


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
    return base,base.new_zeros(()),stats
