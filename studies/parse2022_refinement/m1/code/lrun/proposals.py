"""No reference labels: shared native-grid candidates for training and inference."""
import numpy as np
from scipy import ndimage as ndi
from . import wall,graph,pathway

def tip_votes(axis,sp):
    """Extrapolate only unambiguous skeleton ends. Distances are millimetres.

    A fitted vector points from the traced shaft toward its endpoint. Votes
    are a geometric feature, never a mandate to paint a voxel.
    """
    pts=np.argwhere(axis)
    if len(pts)<3:
        return np.empty(0,np.int64),np.empty(0,np.float32)
    shape=np.asarray(axis.shape)
    nbr=np.asarray([q for q in np.ndindex(3,3,3) if q!=(1,1,1)])-1
    def friends(p):
        q=p+nbr
        q=q[np.all((q>=0)&(q<shape),axis=1)]
        return q[axis[tuple(q.T)]]
    count=np.zeros(len(pts),np.uint8)
    for step in nbr:
        q=pts+step
        ok=np.all((q>=0)&(q<shape),axis=1)
        count[ok]+=axis[tuple(q[ok].T)]
    radii=np.ceil(3.5/sp).astype(int)
    if np.prod(2*radii+1)>100000:
        raise ValueError('Unusual CT spacing for endpoint paths')
    shifts=np.indices(tuple(2*radii+1)).reshape(3,-1).T-radii
    offsets=shifts*sp
    votes={}
    for tip in pts[count==1]:
        prev,current=tip,friends(tip)[0]
        length=np.linalg.norm((tip-current)*sp)
        for _ in range(10):
            if length>=4.: break
            q=friends(current)
            if len(q)!=2:break
            nxt=q[np.any(q!=prev,axis=1)][0]
            length+=np.linalg.norm((current-nxt)*sp)
            prev,current=current,nxt
        vec=(tip-current)*sp
        d=np.linalg.norm(vec)
        if d<1.4 or d<.72*length:continue
        along=(offsets*(vec/d)).sum(1)
        radial=np.sqrt(np.maximum(0.,(offsets**2).sum(1)-along**2))
        use=(along>.0)&(along<=3.2+1.e-6)&(radial<=1.2+1.e-6)
        q=tip+shifts[use]
        ok=np.all((q>=0)&(q<shape),axis=1)
        score=np.exp(-.5*(radial[use][ok]/.85)**2)
        for idx,val in zip(np.ravel_multi_index(q[ok].T,axis.shape),score):
            votes[idx]=max(votes.get(idx,0.),float(val))
    return np.fromiter(votes,dtype=np.int64),np.fromiter(votes.values(),dtype=np.float32)

def build(ct,v,spacing,extract):
    """Build the complete graph before restricting editable sites to the network FOV."""
    box,a,axis,coords=wall.geometry(v,spacing,extract)
    ix,score=tip_votes(axis,np.asarray(spacing,float))
    old=np.ravel_multi_index(coords.T,a.shape)
    ids=np.union1d(old,ix)
    tip=np.zeros(len(ids),np.float16)
    tip[np.searchsorted(ids,ix)]=score
    coords=np.column_stack(np.unravel_index(ids,a.shape)).astype(np.int32)
    item=graph.build(ct[box],a,axis,coords,spacing)
    item.update(pathway.enrich(item))
    return box,a,axis,coords,tip,item
