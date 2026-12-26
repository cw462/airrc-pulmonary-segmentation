"""Shared whole-crop objective for F2 and F3."""
import numpy as np
import torch
import torch.nn.functional as F


def masked_mean(t, mask):
    axes = (1,2,3,4)
    return ((t*mask).sum(axes)/mask.sum(axes).clamp_min(1)).mean()


def path_floor(z, t, path, spacing, valid):
    if len(path)<2:
        return None
    xyz = path[:,:3]
    ok = valid[tuple(xyz.T)]
    edge = np.linalg.norm(np.diff(xyz,axis=0)*np.asarray(spacing),axis=1)
    edge *= ok[:-1] & ok[1:] & (path[:-1,3]==path[1:,3])
    weights = np.zeros(len(path),dtype=np.float32)
    weights[:-1] += .5*edge
    weights[1:] += .5*edge
    keep = weights>0
    if not keep.any():
        return None
    ids, groups = np.unique(path[keep,3],return_inverse=True)
    w = weights[keep]/np.bincount(groups,weights=weights[keep])[groups]
    w = torch.as_tensor(w,device=z.device,dtype=z.dtype)
    groups = torch.as_tensor(groups,device=z.device,dtype=torch.long)
    idx = tuple(torch.as_tensor(xyz[keep],device=z.device,dtype=torch.long).T)
    def coverage(logits):
        return z.new_zeros(len(ids)).scatter_add(0,groups,logits[idx].sigmoid()*w)
    return F.relu(coverage(t).clamp_max(.85)-coverage(z)).mean()


def refine_loss(outputs,aux,labels,ordered,step,arm):
    """Matches the other PARSE continuation loops returning base and extra losses."""
    if arm not in ("F2","F3"):
        raise ValueError(arm)
    logits=outputs[0] if isinstance(outputs,(tuple,list)) else outputs
    label=labels[0] if isinstance(labels,(tuple,list)) else labels
    if logits.ndim!=5 or logits.size(1)!=2:
        raise ValueError("Expected native V binary logits in N,C,Z,Y,X")
    z=logits[:,1:2].float()-logits[:,:1].float()
    t=aux["teacher"].detach().float()
    valid=torch.as_tensor(np.stack([o[3] for o in ordered]),device=z.device,
                          dtype=torch.bool)[:,None]
    if not (z.shape==label.shape==valid.shape==t.shape):
        raise ValueError("Inconsistent native output, labels, validity mask or V reference")
    y=(label==1).float()*valid
    p=z.sigmoid()*valid
    axes=(1,2,3,4)
    dice=1.-((2.*(p*y).sum(axes)+1.)/(p.sum(axes)+y.sum(axes)+1.)).mean()
    bce=masked_mean(F.binary_cross_entropy_with_logits(z,y,reduction="none"),valid)
    path_terms, ctr_terms=[],[]
    for i,(center,path,spacing,inside) in enumerate(ordered):
        center=np.asarray(center,dtype=np.int64)
        path=np.asarray(path,dtype=np.int64)
        inside=np.asarray(inside,dtype=bool)
        pathloss=path_floor(z[i,0],t[i,0],path,spacing,inside)
        if pathloss is not None:
            path_terms.append(pathloss)
        if len(center):
            ind=(i,0,*torch.as_tensor(center,device=z.device,dtype=torch.long).T)
            correct=valid[ind] & (y[ind]>0) & (t[ind]>0)
            ctr_terms.append((F.relu(t[ind].clamp_max(.25)-z[ind])*correct).sum()
                             /correct.sum().clamp_min(1))
    def average(ts):
        return torch.stack(ts).mean() if ts else z.new_zeros(())
    # Preserve correct, low-margin background. Handle tie at zero like argmax.
    tn=valid & (label==0) & (t>=-2.) & (t<=0.)
    bg=masked_mean(F.relu(z-t.clamp_min(-.25)),tn)
    path=average(path_terms)
    center=average(ctr_terms)
    warm=min(1.,(step+1)/1000.)
    return dice+.25*bce, warm*(.03*path+.025*center+.025*bg)
