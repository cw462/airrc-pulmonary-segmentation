"""Native foreground graph for M1, independent of training annotations.

A node is one 26-connected piece of V in a 6.4 mm cell. Edges arise only
from 26-touching V voxels, never from an assigned exterior candidate.
Positions are crop-local ZYX voxel centres. All lengths are in mm.
"""
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

CELL_MM = 6.4
FEATURE_NAMES = (
    "node_log_volume", "component_log_volume", "log_degree",
    "axis_fraction", "axis_present",
    "shape_small", "shape_middle", "shape_large", "linearity", "planarity",
    "exposed_face_fraction", "hydraulic_radius",
    "mean_hu", "std_hu", "hu_vs_foreground", "hu_vs_neighbors",
    "shell_mean_hu", "shell_std_hu", "wall_contrast", "has_shell",
)
DIM = len(FEATURE_NAMES)
_CHUNK = 65536


def _membership(a, coords, sp):
    """Sort V canonically. Reject incomplete or duplicated foreground rows."""
    q = np.asarray(coords)
    if q.ndim != 2 or q.shape[1] != 3 or q.dtype.kind not in 'ui' or not len(q):
        raise ValueError("Expected a nonempty N x 3 integer coordinate array")
    if np.any(q < 0) or np.any(q >= np.asarray(a.shape)):
        raise ValueError("Out-of-crop graph coordinates")
    is_v = a[tuple(q.T)]
    keep = np.flatnonzero(is_v)
    if not len(keep) or len(keep) != np.count_nonzero(a):
        raise ValueError("Graph needs every V voxel once")
    key = np.ravel_multi_index(q[keep].T, a.shape)
    if (key[1:] < key[:-1]).any():
        order = np.argsort(key)
        keep, key = keep[order], key[order]
    if (key[1:] == key[:-1]).any():
        raise ValueError("Duplicate V coordinates")
    pts = q[keep].astype(np.int32, copy=False)
    # The first occupied plane defines the cell origin on each axis. Translation
    # of an identical mask within a larger CT crop leaves the partition intact.
    rel = pts - pts.min(0)
    cell = np.floor((rel * sp + 1.e-6) / CELL_MM).astype(np.int64)
    cell_id = np.ravel_multi_index(cell.T, cell.max(0) + 1)
    return pts, key, cell_id, keep, np.flatnonzero(~is_v)


def _links(pts, key, cells, shape, sp):
    """Sparse shifted-index joins. Look at one of each +/- pair of offsets."""
    n = len(pts)
    strides = np.asarray((shape[1]*shape[2], shape[2], 1), np.int64)
    face = np.prod(sp) / sp
    area = np.full(n, 2. * face.sum(), np.float64)
    inside, across = [], []
    for step in product((-1,0,1), repeat=3):
        if step <= (0,0,0):
            continue
        delta = np.asarray(step, np.int32)
        hit = np.searchsorted(key, key + delta @ strides)
        valid = np.flatnonzero(hit < n)
        # Coordinate equality also disallows wrapping at row or plane ends.
        valid = valid[(pts[hit[valid]] == pts[valid] + delta).all(1)]
        if not len(valid):
            continue
        i = valid.astype(np.int32)
        j = hit[valid].astype(np.int32)
        if np.count_nonzero(delta) == 1:
            # Areas crossing a cell interface inside V are not vessel surfaces.
            w = face[np.argmax(delta)]
            area[i] -= w
            area[j] -= w
        same = cells[i] == cells[j]
        if same.any():
            inside.append((i[same], j[same]))
        if not same.all():
            across.append((i[~same], j[~same]))
    if inside:
        u, v = (np.concatenate(items) for items in zip(*inside))
        inside.clear()
        graph = csr_matrix((np.ones(len(u), np.uint8), (u,v)), shape=(n,n))
        count, labels = connected_components(graph, directed=False)
        del graph, u, v
    else:
        count, labels = n, np.arange(n, dtype=np.int32)
    if across:
        u, v = (labels[np.concatenate(items)].astype(np.int64) for items in zip(*across))
        unique = np.unique(np.concatenate((u*count+v, v*count+u)))
        edge = np.stack((unique//count, unique%count))
    else:
        edge = np.empty((2,0), dtype=np.int64)
    return labels, edge, np.maximum(0., area)


def _shape(pts, sp, labels, mass):
    # Three eigenvalues are invariant to global translation and axis flips
    # for a fixed partition. Include within-voxel physical extent.
    mm = pts * sp
    mean = np.column_stack([np.bincount(labels, weights=col) for col in mm.T]) / mass[:,None]
    mm -= mean[labels]
    cov = np.empty((len(mass),3,3), dtype=np.float64)
    for i in range(3):
        for j in range(i,3):
            val = np.bincount(labels, weights=mm[:,i]*mm[:,j]) / mass
            if i == j:
                val += sp[i]**2 / 12.
            cov[:,i,j] = cov[:,j,i] = val
    eig = np.linalg.eigvalsh(cov).clip(min=0.)
    std = np.sqrt(eig) / CELL_MM
    s, m, l = std.T
    return s, m, l, (l-m)/np.maximum(l,1.e-8), (m-s)/np.maximum(l,1.e-8)


def _moments(values, ids, counts):
    denom = np.maximum(counts,1)
    avg = np.bincount(ids, weights=values, minlength=len(counts)) / denom
    var = np.bincount(ids, weights=values*values, minlength=len(counts)) / denom - avg**2
    return avg, np.sqrt(np.maximum(0.,var))


def build(ct, a, axis, coords, spacing):
    """Return x[G,DIM], edge[2,E], node[N], mass[G] as contiguous arrays.

    ct is raw HU. a is the cropped V mask, axis its predicted skeleton.
    coords contains each V point once plus the exterior candidate shell.
    Exterior points borrow their nearest physical V node, without increasing
    that node's foreground mass, building any edges, or changing its shape.
    """
    ct, a, axis, coords = map(np.asarray, (ct,a,axis,coords))
    sp = np.asarray(spacing, dtype=np.float64)
    if (a.ndim != 3 or a.shape != axis.shape or a.shape != ct.shape or
            a.dtype != np.bool_ or axis.dtype != np.bool_ or ct.dtype.kind not in 'iuf'):
        raise ValueError("Expected native CT and matched Boolean V and axis masks")
    if sp.shape != (3,) or not np.all(np.isfinite(sp) & (sp >= .01)):
        raise ValueError("Expected a positive spacing vector in ZYX mm")
    if any(np.any(s & ~m) for s,m in zip(axis,a)):
        raise ValueError("Predicted axis outside V")
    pts, key, cells, keep, shell = _membership(a,coords,sp)
    labels, edge, area = _links(pts,key,cells,a.shape,sp)
    del key, cells
    node = np.empty(len(coords), dtype=np.int32)
    node[keep] = labels
    if len(shell):
        tree = cKDTree(pts*sp)
        for start in range(0,len(shell),_CHUNK):
            part = shell[start:start+_CHUNK]
            _, point = tree.query(coords[part]*sp, k=1)
            node[part] = labels[point]
        del tree

    mass = np.bincount(labels).astype(np.float64)
    n = len(mass)
    volume = mass * np.prod(sp)
    skeleton = np.bincount(labels, weights=axis[tuple(pts.T)], minlength=n)
    exposed = np.bincount(labels, weights=area, minlength=n)
    exposed_ratio = exposed / (2.*volume * (1./sp).sum())
    # 2V/S equals radius for a long cylinder. Interior cells with no exposed
    # faces saturate, without assigning artificial surfaces at cell interfaces.
    thickness = np.minimum(2.*volume / np.maximum(exposed,1.e-8), CELL_MM) / CELL_MM
    row, col = edge
    degree = np.bincount(row,minlength=n)
    graph = csr_matrix((np.ones(len(row),np.uint8),(row,col)),shape=(n,n))
    _, component = connected_components(graph,directed=False)
    whole_volume = np.bincount(component,weights=volume)[component]
    hu = np.asarray(ct[tuple(coords.T)],dtype=np.float64)
    if not np.isfinite(hu).all():
        raise ValueError("Nonfinite candidate HU")
    np.clip(hu,-1000.,1100.,out=hu)
    hu /= 500.
    mu, sd = _moments(hu[keep],labels,mass)
    diff = mu - hu[keep].mean()
    adjacent = np.bincount(row,weights=mu[col],minlength=n)
    neighbor_diff = np.where(degree>0,mu-adjacent/np.maximum(degree,1),0.)
    exterior = np.bincount(node[shell],minlength=n)
    outer, variation = _moments(hu[shell],node[shell],exterior)
    has_shell = exterior > 0
    contrast = np.where(has_shell,mu-outer,0.)
    x = np.column_stack((
        np.log1p(volume)/6., np.log1p(whole_volume)/12., np.log1p(degree)/3.,
        skeleton/mass, skeleton>0, *_shape(pts,sp,labels,mass),
        exposed_ratio, thickness, mu, sd, diff, neighbor_diff,
        outer, variation, contrast, has_shell,
    ))
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape != (n,DIM) or not np.isfinite(x).all():
        raise ValueError("Invalid native graph features")
    return dict(x=x, edge=np.ascontiguousarray(edge,dtype=np.int64),
                node=node, mass=mass.astype(np.float32))
