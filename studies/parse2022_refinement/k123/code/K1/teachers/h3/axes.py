"""Undirected 3-D tangent bins and sparse supervision for ordered GT paths."""
import itertools
import math
import numpy as np
import torch
from torch.nn import functional as F


# First nonzero component positive. All coordinates use z, y, x.
DIRECTIONS = tuple(d for d in itertools.product((-1,0,1), repeat=3)
                   if d > (0,0,0))
assert len(DIRECTIONS)==13
LOOKUP = np.full((3,3,3), -1, dtype=np.int64)
for j,d in enumerate(DIRECTIONS):
    for sign in (1,-1):
        LOOKUP[tuple(1 + sign*t for t in d)] = j


def line_kernels(channels):
    """13 axes x 2 endpoints per feature; grouped fixed convolutions only gather neighbors."""
    bank=torch.zeros(13,2,1,3,3,3)
    for j,d in enumerate(DIRECTIONS):
        for k,sign in enumerate((-1,1)):
            bank[(j,k,0)+tuple(1+sign*a for a in d)]=1.
    return bank.reshape(26,1,3,3,3).repeat(channels,1,1,1,1)


def along_lines(a,prob,bank,radius):
    """Soft mixture of endpoint contrasts; both statistics are invariant to line reversal."""
    b,c,z,y,x=a.shape
    if tuple(prob.shape)!=(b,13,z,y,x) or radius not in (1,2):
        raise ValueError('Expected registered directions and radius 1 or 2')
    # Replicate padding has no wrap-around at a crop face.
    ext=F.pad(a,(radius,)*6,mode='replicate')
    ends=F.conv3d(ext,bank.to(dtype=a.dtype),dilation=radius,groups=c)
    left,right=ends.reshape(b,c,13,2,z,y,x).unbind(3)
    w=prob[:,None].to(ends.dtype)
    mean=(((left+right)*.5)*w).sum(2)-a
    mismatch=((left-right).abs()*w).sum(2)
    return torch.cat((mean,mismatch),1)


def tangent_targets(path,inside,mm):
    """Consecutive, same-segment, valid 26-connected GT points only. No chord across gaps.
    Return sparse [cell_zyx, probabilities] on the half grid. Several incident tangents
    contribute with their physical half-edge lengths instead of overwriting a crossing.
    """
    if len(path)<2:
        return None
    pts=path[:,:3]
    edges=np.diff(pts,axis=0)
    valid=inside[tuple(pts.T)]
    ok=((path[1:,3]==path[:-1,3]) & valid[1:] & valid[:-1]
        & (np.max(np.abs(edges),axis=1)==1))
    if not ok.any():
        return None
    diff=edges[ok]
    labels=LOOKUP[tuple((diff+1).T)]
    length=np.linalg.norm(diff*mm,axis=1)
    both=np.concatenate([pts[:-1][ok],pts[1:][ok]],axis=0)//2
    cells,inverse=np.unique(both,axis=0,return_inverse=True)
    hist=np.zeros((len(cells),13),dtype=np.float64)
    np.add.at(hist,(inverse.reshape(-1),np.tile(labels,2)),np.tile(.5*length,2))
    return cells, (hist/hist.sum(1,keepdims=True)).astype(np.float32)


def tangent_loss(raw,paths):
    """Per-cell soft CE / log(13), averaged per eligible crop. No dense target volume."""
    if raw.ndim!=5 or raw.shape[1]!=13 or len(paths)!=len(raw):
        raise ValueError("Invalid tangent grid")
    scores=raw.float()
    losses=[]; quality=[]; n=0
    for i,item in enumerate(paths):
        if item is None: continue
        cells,hist=item
        ix=tuple(torch.as_tensor(cells,dtype=torch.long,device=raw.device).T)
        logits=scores[i].movedim(0,-1)[ix]
        target=torch.as_tensor(hist,dtype=torch.float32,device=raw.device)
        losses.append(-(F.log_softmax(logits,-1)*target).sum(-1).mean()/math.log(13.))
        quality.append(target.gather(1,logits.detach().argmax(-1,keepdim=True)).mean())
        n+=len(cells)
    ce=torch.stack(losses).mean() if losses else scores.sum()*0.
    qa=torch.stack(quality).mean() if quality else scores.new_zeros(())
    return ce,dict(orient_ce=ce.detach(),orient_cells=scores.new_tensor(float(n)),
                   orient_agreement=qa.detach())
