"""M1 native voxel geometry, wall profiles, and separate training-only targets.

The crop and all features are fixed by the frozen mask, CT and voxel spacing.
Coordinates are integer voxel centres in crop-local ZYX order. The caller must
apply the arm-specific predicted-axis policy and retain these sites in training.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


RADIUS = 1.6
TOL = 1.e-6
CLIP_MM = 4.
OFFSETS = np.arange(-5, 6, dtype=np.float32) * .8
N = len(OFFSETS)
FEATURES = N * 3 + 6 * 2 + 4


def _spacing(spacing):
    sp = np.asarray(spacing, dtype=np.float64)
    if sp.shape != (3,) or not np.isfinite(sp).all() or not (sp > 0).all():
        raise ValueError("Spacing must be a physical ZYX vector")
    if min(sp) < .01:
        raise ValueError("Check native spacing units (mm)")
    return sp


def _mask(a):
    if a.ndim != 3 or not a.any():
        raise ValueError('Expected nonempty 3D mask')
    if a.dtype != np.bool_ and any(not ((s == 0) | (s == 1)).all() for s in a):
        raise ValueError('Expected binary mask')
    return a.astype(bool, copy=False)


def _coords(coords, shape):
    pts = np.asarray(coords)
    if (pts.ndim != 2 or pts.shape[1] != 3 or pts.dtype.kind not in 'iu' or
            (pts < 0).any() or (pts >= np.asarray(shape)).any()):
        raise ValueError("Expected crop-local ZYX coordinates")
    return pts.astype(np.int32, copy=False)


def bounds(m, sp):
    out = []
    for ax, s in enumerate(sp):
        ii = np.flatnonzero(m.any(axis=tuple(j for j in range(3) if j != ax)))
        # Includes a margin wider than the proposal band + longest CT ray.
        pad = int(np.ceil(8. / s)) + 2
        out.append(slice(max(0, ii[0] - pad), min(m.shape[ax], ii[-1] + 1 + pad)))
    return tuple(out)


def skeleton(mask, extract):
    points = np.asarray(extract(mask.copy()))
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or not np.equal(points, points.astype(int)).all()):
        raise ValueError('Expected nonempty integral ZYX skeleton')
    pts = _coords(points.astype(int), mask.shape)
    if not mask[tuple(pts.T)].all():
        raise ValueError('Skeleton must lie in the foreground')
    result = np.zeros_like(mask, dtype=bool)
    result[tuple(pts.T)] = True
    return result


def geometry(v, spacing, extract):
    """The candidate radius is physical. V interior and protected axis are retained."""
    sp = _spacing(spacing)
    v = _mask(v)
    box = bounds(v, sp)
    a = np.ascontiguousarray(v[box])
    axis = skeleton(a, extract)
    radii = np.floor((RADIUS + TOL) / sp).astype(int)
    shape = tuple(2 * radii + 1)
    if math.prod(shape) > 50000:
        raise ValueError("Check native voxel spacing units")
    offsets = np.indices(shape).reshape(3, -1).T - radii
    ball = np.linalg.norm(offsets * sp, axis=1).reshape(shape) <= RADIUS + TOL
    editable = ndi.binary_dilation(a, structure=ball)
    coords = np.argwhere(editable).astype(np.int32)
    return box, a, axis, coords


def features(ct_crop, a, coords, spacing, chunk=32768):
    """Yield (slice, float16 rows) in K2 order. No labels or patient-specific lookup."""
    sp = _spacing(spacing)
    if ct_crop.shape != a.shape or chunk < 1:
        raise ValueError("Grid or chunk mismatch")
    a = _mask(a)
    coords = _coords(coords, a.shape)
    occ = a.astype(np.float32)
    smooth = ndi.gaussian_filter(occ, sigma=.85/sp, mode='nearest')
    hu = ct_crop.astype(np.float32, copy=True)
    if not np.isfinite(hu).all():
        raise ValueError('Nonfinite HU image')
    np.clip(hu, -1000., 1100., out=hu)
    hu /= 500.
    for start in range(0, len(coords), chunk):
        sl = slice(start, min(len(coords), start + chunk))
        p = coords[sl]
        idx = tuple(p.T)
        grad = []
        for j, s in enumerate(sp):
            lo, hi = p.copy(), p.copy()
            lo[:, j] = np.maximum(0, p[:, j] - 1)
            hi[:, j] = np.minimum(a.shape[j] - 1, p[:, j] + 1)
            grad.append((smooth[tuple(lo.T)] - smooth[tuple(hi.T)]) / (2 * s))
        g = np.stack(grad, axis=1)
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        direction = g / np.maximum(norm, 1.e-6)
        direction[norm[:, 0] < 1.e-5] = 0.  # centreline or symmetric core
        center = p[:, :, None]
        grid = center + (direction/sp)[:, :, None]*OFFSETS

        def interp(x, q):
            return ndi.map_coordinates(x, q.transpose(1, 0, 2), order=1,
                                       mode='nearest', prefilter=False)

        line = interp(hu, grid)
        shape = interp(occ, grid)
        core = (line*shape).sum(1, keepdims=True) / shape.sum(1, keepdims=True).clip(.5)
        pairs = []
        for r in (1.6, 3.2):
            shift = np.eye(3) * r / sp
            u, w = interp(hu, center + shift), interp(hu, center - shift)
            pairs.extend([np.sort((u+w)*.5, axis=1), np.sort(np.abs(u-w), axis=1)])
        f = np.concatenate([line, line-core, shape, *pairs, smooth[idx][:, None],
                            norm, core, occ[idx][:, None]], axis=1)
        if f.shape[1] != FEATURES or not np.isfinite(f).all():
            raise ValueError("Invalid wall profiles")
        yield sl, f.astype(np.float16)


def _distance(points, reference, sp):
    """Sparse distances. No full-volume EDT or multi-channel coordinate map."""
    out = np.full(len(points), CLIP_MM, np.float64)
    if len(points) and len(reference):
        tree = cKDTree(np.asarray(reference, np.float64) * sp)
        for i in range(0, len(points), 65536):
            part = slice(i, i + 65536)
            dist, _ = tree.query(points[part] * sp, distance_upper_bound=CLIP_MM + TOL)
            out[part] = np.minimum(dist, CLIP_MM)
    return out


def targets(gt, v, spacing, extract, box, coords):
    """Train only. Output float32 rows [Y, S(Y), far, reliable support, distance_mm].

    Distance is to the nearest opposite-label voxel centre, clipped to 4 mm.
    It is an auxiliary weight, not a surface-to-surface HD95 measurement.
    """
    sp = _spacing(spacing)
    gt, v = _mask(gt), _mask(v)
    if gt.shape != v.shape:
        raise ValueError('Different native training grids')
    points = _coords(coords, gt[box].shape)
    idx = tuple(points.T)
    g, a = gt[box], v[box]
    y, base = g[idx], a[idx]
    # Skeletonize the full GT before indexing the V crop. Cropping GT first
    # could truncate true vessels and move their centres.
    axis = skeleton(gt, extract)[box][idx]
    anchor = y.copy()
    anchor[~base] = _distance(points[~base], np.argwhere(g & a), sp) <= RADIUS + TOL

    # The nearest opposite-class centre must have a face neighbour of the
    # query class: otherwise moving one step toward the query shortens distance.
    # Keep an extra 4 mm halo in case GT extends past a supplied crop.
    lo = np.asarray([sl.indices(n)[0] for sl, n in zip(box, gt.shape)])
    hi = np.asarray([sl.indices(n)[1] for sl, n in zip(box, gt.shape)])
    halo = np.ceil(CLIP_MM / sp).astype(int)
    start = np.maximum(lo - halo, 0)
    end = np.minimum(hi + halo, gt.shape)
    patch = gt[tuple(map(slice, start, end))]
    q = points + (lo - start)
    dist = np.empty(len(q), np.float64)
    inner = patch & ~ndi.binary_erosion(patch, border_value=1)
    dist[~y] = _distance(q[~y], np.argwhere(inner), sp)
    del inner
    outer = ~patch & ndi.binary_dilation(patch, border_value=0)
    dist[y] = _distance(q[y], np.argwhere(outer), sp)
    far = ~y & (dist > RADIUS + TOL)
    return np.ascontiguousarray(np.column_stack([y, axis, far, anchor, dist]), dtype=np.float32)
