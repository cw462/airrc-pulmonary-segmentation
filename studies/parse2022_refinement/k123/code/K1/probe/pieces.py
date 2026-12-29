"""Native-grid action definitions from K0. Distances in mm, zyx order."""
import numpy as np
import itertools

def need(cond,msg):
    if not cond: raise ValueError(msg)


def pieces(idx,shape,spacing,mm=6.4):
    """26-neighbour components clipped to fixed native-index physical boxes.
    Sparse adjacency uses only changed indices, never the whole CT volume.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(idx): return np.empty(0,np.int64)
    need(np.all(idx[1:]>idx[:-1]),'Unsorted or duplicate indices')
    points=np.array(np.unravel_index(idx,shape)).T
    bins=np.floor(points*np.asarray(spacing)/mm+1e-9).astype(np.int64)
    sources=[]; targets=[]
    for a in itertools.product(range(-1,2),repeat=3):
        if a<=(0,0,0): continue
        q=points+a
        ii=np.flatnonzero(((q>=0)&(q<shape)).all(1))
        if not len(ii):continue
        target=np.ravel_multi_index(q[ii].T,shape)
        jj=np.minimum(np.searchsorted(idx,target),len(idx)-1)
        ok=(idx[jj]==target)&(bins[ii]==bins[jj]).all(1)
        sources.extend(ii[ok]); targets.extend(jj[ok])
    mat=coo_matrix((np.ones(len(sources),np.int8),(sources,targets)),shape=(len(idx),len(idx)))
    return connected_components(mat,directed=False)[1].astype(np.int64)


RADIUS=1.6
count=np.count_nonzero


def near(y,flat,spacing):
    """For changed voxels only. Exists a voxel of the opposite GT class within 1.6 mm."""
    spacing=np.asarray(spacing,float)
    if spacing.shape!=(3,) or not np.all(np.isfinite(spacing)&(spacing>0)):
        raise ValueError('间距无效')
    radius=np.floor(RADIUS/spacing+1e-9).astype(int)
    if np.prod(2*radius+1)>50000:
        raise ValueError('检查物理单位')
    offsets=[np.asarray(q)-radius for q in np.ndindex(tuple(2*radius+1))]
    offsets=sorted((q for q in offsets if np.any(q) and np.linalg.norm(q*spacing)<=RADIUS+1e-8),
                   key=lambda q:np.linalg.norm(q*spacing))
    out=np.zeros(len(flat),bool)
    for start in range(0,len(flat),100000):
        s=slice(start,start+100000)
        c=np.array(np.unravel_index(flat[s],y.shape)).T
        t=y.ravel()[flat[s]]
        for q in offsets:
            idx=np.flatnonzero(~out[s])
            if not len(idx): break
            p=c[idx]+q
            valid=np.all((p>=0)&(p<np.asarray(y.shape)),axis=1)
            out[s][idx[valid]]=y[tuple(p[valid].T)]!=t[idx[valid]]
    return out
