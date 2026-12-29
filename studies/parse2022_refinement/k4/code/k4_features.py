"""Inference-visible, native-grid features for local add and drop decisions."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from krun.pieces import pieces
from k23 import profile
from evaluation.skeleton_metrics import skeleton_coordinates


def _box(v, points, sp):
    """Keep the V tree and all candidates, with space for the K2 normal lines."""
    pad = np.ceil(8.0 / sp).astype(int) + 2
    start = points.min(0)
    end = points.max(0)
    for i in range(3):
        ix = np.flatnonzero(v.any(axis=tuple(j for j in range(3) if j != i)))
        start[i] = min(start[i], ix[0])
        end[i] = max(end[i], ix[-1])
    start = np.maximum(start - pad, 0)
    end = np.minimum(end + pad + 1, v.shape)
    return tuple(slice(a, b) for a, b in zip(start, end)), start


def _axis_features(ct, v, points, sp):
    """Physical radius is the distance from a V skeleton point to background."""
    axis = skeleton_coordinates(v)
    if not len(axis):
        raise ValueError('Missing predicted V skeleton')
    mm = axis * sp
    distance, nearest = cKDTree(mm).query(points * sp)
    outer = ndi.binary_dilation(v)
    outer[v] = False
    shell = np.column_stack(np.nonzero(outer))
    radius = cKDTree(shell * sp).query(mm)[0]
    # The Chebyshev unit ball gives 26-connectivity on the voxel lattice.
    d = cKDTree(axis).query(axis, k=4, p=np.inf)[0][:, 1:]
    degree = (d <= 1).sum(1)
    values = np.clip(ct[tuple(axis.T)].astype(float), -1000., 1100.)
    return distance, radius[nearest], degree[nearest], values[nearest]


def _wall_features(ct, v, points, sp):
    """Use the same smoothed outward normal and 11 samples as the K2 head."""
    data = np.empty((len(points), 12), dtype=np.float32)
    for sl, f in profile.features(ct, v, points, sp):
        f = f.astype(np.float32)
        hu = f[:, :11] * 500.
        core = f[:, -2] * 500.
        inner = hu[:, 2:5].mean(1)
        outer = hu[:, 6:9].mean(1)
        data[sl] = np.column_stack((
            f[:, -4], f[:, -3], core, hu[:, 5] - core, inner, outer, inner - outer,
            (hu[:, 4] - hu[:, 6]) / 1.6, (-np.diff(hu, axis=1)).max(1) / .8,
            hu[:, 3:8].std(1), f[:, 22:33].sum(1) * .8, core - hu[:, 9:].mean(1)))
    return data


def extract(ct, v, k2, k3, sp, aux_idx, aux, h=None, j=None):
    """Return flat voxel indices and a fixed-width feature matrix per action.

    Masks are boolean ZYX, CT is in HU, spacing in mm. aux_idx is the sorted
    support for columns [V foreground logit margin, K3 prototype score].
    The optional H and J masks contribute only drops and adds respectively.
    """
    sp = np.asarray(sp, float)
    if sp.shape != (3,) or not np.all(np.isfinite(sp) & (sp > 0)):
        raise ValueError('Expected positive native ZYX spacing')
    if v.ndim != 3 or ct.shape != v.shape or any(
            a.shape != v.shape or a.dtype != np.bool_ for a in (v, k2, k3, h, j)
            if a is not None):
        raise ValueError('Expected CT and binary masks on the same native grid')
    changed = k2 != v
    changed |= k3 != v
    if h is not None:
        changed |= h < v
    if j is not None:
        changed |= j > v
    support = np.flatnonzero(changed)
    del changed
    old = v.ravel()[support]
    ia, idel = support[~old], support[old]
    ga = pieces(ia, v.shape, sp)
    gd = pieces(idel, v.shape, sp)
    na = int(ga.max()) + 1 if ga.size else 0
    idx = np.concatenate((ia, idel))
    group = np.concatenate((ga, gd + na))
    size = np.bincount(group)
    add = np.arange(len(size)) < na
    aux_idx = np.asarray(aux_idx)
    aux = np.asarray(aux)
    if aux_idx.ndim != 1 or aux.shape != (len(aux_idx), 2) or np.any(aux_idx[1:] <= aux_idx[:-1]):
        raise ValueError('Expected a strictly increasing auxiliary index and two feature columns')
    pos = np.searchsorted(aux_idx, idx)
    if (pos >= len(aux_idx)).any() or not np.array_equal(aux_idx[pos], idx):
        raise ValueError('Missing V or K3 features for candidate voxels')
    margin, score = aux[pos].astype(float).T
    cols = {}

    def pool(name, values, sd=False):
        values = np.asarray(values, dtype=float)
        mean = np.bincount(group, weights=values) / size
        cols[name] = mean
        if sd:
            second = np.bincount(group, weights=values * values) / size
            cols[name + '_sd'] = np.sqrt(np.maximum(0., second - mean * mean))

    coords = np.array(np.unravel_index(idx, v.shape)).T
    lo = np.full((len(size), 3), v.shape, dtype=int)
    hi = np.zeros_like(lo)
    np.minimum.at(lo, group, coords)
    np.maximum.at(hi, group, coords)
    ext = hi - lo + 1
    span = np.sort(ext * sp, axis=1)
    cols['log_voxels'] = np.log1p(size)
    cols['log_mm3'] = np.log1p(size * sp.prod())
    cols['span_mm'] = span[:, 2]
    cols['aspect'] = span[:, 2] / span[:, 0]
    cols['box_fill'] = size / ext.prod(1)

    direction = add[group]
    from2 = k2.ravel()[idx] == direction
    from3 = k3.ravel()[idx] == direction
    pool('k2_fraction', from2)
    pool('k3_fraction', from3)
    pool('agreement', from2 & from3)
    pool('h_drop', (~direction & ~h.ravel()[idx]) if h is not None else np.zeros_like(direction))
    pool('j_add', (direction & j.ravel()[idx]) if j is not None else np.zeros_like(direction))
    pool('v_margin', margin, True)
    pool('v_abs_margin', np.abs(margin))
    pool('k3_proto', score, True)
    pool('proto_disagrees', (margin >= 0) != (score >= 0))

    if len(idx):
        box, origin = _box(v, coords, sp)
        c = coords - origin
        anchor = np.ascontiguousarray(v[box])
        image = ct[box]
        dist, radius, degree, axis_hu = _axis_features(image, anchor, c, sp)
        wall = _wall_features(image, anchor, c, sp)
    else:
        dist = radius = degree = axis_hu = np.empty(0)
        wall = np.empty((0, 12))
    hu = np.clip(ct.ravel()[idx].astype(float), -1000., 1100.)
    pool('axis_mm', dist, True)
    pool('radius_mm', radius, True)
    pool('axis_over_radius', dist / radius)
    pool('on_axis', dist == 0)
    pool('near_tip', degree <= 1)
    pool('near_junction', degree >= 3)
    pool('axis_hu', axis_hu)
    pool('hu_minus_axis', hu - axis_hu, True)
    pool('hu', hu, True)
    labels = ('smooth_occupancy', 'occupancy_gradient', 'core_hu', 'hu_minus_core',
              'inner_hu', 'outer_hu', 'normal_contrast', 'normal_slope', 'steepest_slope',
              'wall_hu_sd', 'occupied_span_mm', 'core_to_outer')
    for name, values in zip(labels, wall.T):
        pool(name, values, name in ('hu_minus_core', 'normal_contrast', 'normal_slope'))

    # Six face areas account for anisotropic voxels. Neighbours in the same
    # deletion block do not constitute a connection to the surviving vessel.
    face_area = sp.prod() / sp
    contact = np.zeros(len(idx))
    for axis in range(3):
        for side in (-1, 1):
            q = coords.copy()
            q[:, axis] += side
            ok = (q[:, axis] >= 0) & (q[:, axis] < v.shape[axis])
            loc = np.ravel_multi_index(q[ok].T, v.shape)
            retained = v.ravel()[loc] & ~np.isin(loc, idel)
            contact[ok] += retained * face_area[axis]
    pool('touches_v', contact > 0)
    cols['contact_mm2'] = np.bincount(group, weights=contact)
    for r in (1.6, 3.2, 6.4):
        offsets = np.diag(np.maximum(1, np.rint(r / sp).astype(int)))
        q = np.clip(coords[:, None, :] + np.r_[offsets, -offsets], 0, np.array(v.shape) - 1)
        loc = tuple(q.transpose(2, 0, 1))
        occ = v[loc]
        samples = np.clip(ct[loc].astype(float), -1000., 1100.)
        pool('v_occupancy_%.1f' % r, occ.mean(1))
        pool('v_opposite_pairs_%.1f' % r, (occ[:, :3] & occ[:, 3:]).sum(1))
        pool('hu_contrast_%.1f' % r, hu - samples.mean(1))
        pool('hu_spread_%.1f' % r, samples.std(1))
    x = np.column_stack(list(cols.values())).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite block features')
    return dict(idx=idx, group=group, add=add, size=size, x=x, names=np.asarray(list(cols)))
