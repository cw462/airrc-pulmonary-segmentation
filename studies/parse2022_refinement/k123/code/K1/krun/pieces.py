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
