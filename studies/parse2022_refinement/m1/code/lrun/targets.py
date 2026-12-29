"""Training-only counterfactual supervision. Targets never enter graph construction."""
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

def boundary(m):
    return np.argwhere(m & ~ndi.binary_erosion(m,border_value=0))

def _owner(pts,ids,shape):
    f=np.ravel_multi_index(pts.T,shape)
    if np.any(f[1:]<=f[:-1]):raise ValueError('Unsorted graph coordinates')
    flat=np.r_[f,np.iinfo(np.int64).max]
    owners=np.r_[ids,-1]
    def map_to(query):
        x=np.ravel_multi_index(query.T,shape)
        i=np.searchsorted(flat,x)
        return np.where(flat[i]==x,owners[i],-1)
    return map_to

def _branches(graph,skel,v,owner,n):
    # Fraction of reference branch length attributable to this node:
    # each edge gives half of its length to each of its endpoints.
    active=v[tuple(skel.T)]
    nodes=np.where(active,owner(skel),-1)
    if (nodes[active]<0).any():raise ValueError('Lost reference skeleton mapping')
    risk=np.zeros(n,np.float32)
    for b in graph['branches']:
        if b['exclusion_reason']:continue
        e=np.asarray(b['edges'],np.int64)
        w=np.asarray(b['edge_lengths_mm'],float)
        if not len(e):continue
        denom=float(b['length_mm'])
        if denom<=0:raise ValueError('Empty reference branch')
        key=nodes[e]
        def coverage(hit):
            return math.fsum(w*hit.astype(float).sum(1)*.5)/denom
        if coverage(key>=0)<.8:continue
        for node in np.unique(key[key>=0]):
            if coverage((key>=0)&(key!=node))<.8:
                risk[node]=1.
    return risk

def surface_targets(gt,v,sp,owner,n,points):
    """Point tail exposure on addition and a joint delete-the-node stress test.

    A GT surface point is newly uncovered when the nearest remaining or newly
    exposed V surface is farther than the frozen patient's HD95. Check all
    affected points together, including the actual surfaces exposed by cutting.
    """
    sp=np.asarray(sp,dtype=float)
    ref,pred=boundary(gt),boundary(v)
    rg,pg=ref*sp,pred*sp
    rt,pt=cKDTree(rg),cKDTree(pg)
    d,i=pt.query(rg)
    rev=rt.query(pg)[0]
    limit=float(max(np.percentile(d,95),np.percentile(rev,95)))
    # This is a potential surface point, not necessarily exposed in the final mask.
    dist=rt.query(points*sp)[0]
    outside=(dist>limit+1.e-6)&~gt[tuple(points.T)]
    pred_ids=owner(pred)
    if (pred_ids<0).any():raise ValueError('V surface with no node')
    # New exposed surface for each joint deletion.
    fg=np.argwhere(v)
    ids=owner(fg)
    exposed={}
    for ax in range(3):
        for step in (-1,1):
            q=fg.copy()
            q[:,ax]+=step
            keep=(q[:,ax]>=0)&(q[:,ax]<v.shape[ax])
            rows=np.flatnonzero(keep)
            rows=rows[v[tuple(q[rows].T)]]
            rows=rows[owner(q[rows])!=ids[rows]]
            for r in rows:exposed.setdefault(ids[r],[]).append(q[r])
    # Each reference point only needs a check for its nearest surface owner.
    gid=pred_ids[i]
    order=np.argsort(gid,kind='stable')
    cuts=np.cumsum(np.bincount(gid,minlength=n))
    target=np.zeros(n,np.float32)
    for k,subset in enumerate(np.split(order,cuts[:-1])):
        near=subset[d[subset]<=limit+1.e-6]
        if not len(near):continue
        points0=rg[near]
        mid=(points0.max(0)+points0.min(0))*.5
        radius=np.linalg.norm(points0-mid,axis=1).max()+limit+2.e-6
        other=np.asarray(pt.query_ball_point(mid,radius),np.int64)
        candidates=pg[other[pred_ids[other]!=k]]
        if k in exposed:
            candidates=np.concatenate((candidates,np.asarray(exposed[k])*sp))
        remaining=(cKDTree(candidates).query(points0)[0] if len(candidates)
                   else np.full(len(near),np.inf))
        target[k]=np.mean(remaining>limit+1.e-6)
    return outside.astype(np.float32),target,limit

def training(site,gt,v,sp,direction,points,item):
    inside=v[tuple(points.T)]
    idx=item['node'][inside]
    n=len(item['mass'])
    if len(idx)!=np.count_nonzero(v) or not np.array_equal(np.bincount(idx,minlength=n),item['mass']):
        raise ValueError('Incorrect graph mass')
    owner=_owner(points[inside],idx,v.shape)
    skel=np.asarray(site.skeleton_coordinates(gt.copy()),np.int64)
    branches=site.extract_reference_branches(skel,tuple(sp[::-1]),tuple(direction))
    branch=_branches(branches,skel,v,owner,n)
    tail,drop,limit=surface_targets(gt,v,sp,owner,n,points)
    return tail,drop,branch,limit
