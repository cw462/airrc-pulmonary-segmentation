"""Additional segment-level training on complete, non-overlapping sets of editable nodes."""
import numpy as np
import torch
from m4_batch import inputs

def plan(case):
    bits=case.bits[tuple(case.pos.T)]
    move=(bits&48)>0
    selected=np.unique(case.owner[move])
    selected=selected[(case.weight[selected]>0)|(case.cov[selected]>=.70)]
    return selected

def branch_term(model,cases,step):
    rng=np.random.default_rng(step+42026)
    for j in rng.permutation(len(cases)):
        c=cases[j]
        if not hasattr(c,'active_branches'):c.active_branches=plan(c)
        if not len(c.active_branches):continue
        k=rng.choice(c.active_branches)
        where=c.owner==k
        coords=c.pos[where]
        flags=c.bits[tuple(coords.T)]
        valid=(flags&48)>0
        pts=coords[valid]
        # A branch can cross several patch boundaries. Each node contributes once.
        centers,inv=np.unique(pts//32*32+16,axis=0,return_inverse=True)
        rel=pts-centers[inv]+16
        arr=[np.stack(items) for items in zip(*(c.patch(q) for q in centers))]
        fine,coarse,_=inputs(arr)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=model(fine,coarse)
        action=((flags[valid]&32)!=0).astype(np.int64)
        pos=np.ravel_multi_index((inv,action,*rel.T),result.shape)
        q=result.flatten()[torch.as_tensor(pos,device='cuda')].float().sigmoid()
        coeff=c.edge[where][valid]*np.where(action,1.,-1.)
        change=(q*torch.as_tensor(coeff,device='cuda',dtype=torch.float32)).sum()
        w=float(c.weight[k])
        if w:
            return .6*w*torch.relu(min(.85-float(c.cov[k]),0.)-change)
        return .6*torch.relu(.8-float(c.cov[k])-change)
    raise RuntimeError('no eligible branches')
