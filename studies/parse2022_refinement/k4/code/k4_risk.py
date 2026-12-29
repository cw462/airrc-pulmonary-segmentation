"""Per-action training targets on the native grid, relative to frozen V."""
import math

import numpy as np
from scipy.spatial import cKDTree

from evaluation.branch_metrics import extract_reference_branches
from evaluation.skeleton_metrics import skeleton_coordinates


def _faces(flat, shape):
    """Flat indices of each face neighbour, with explicit image boundaries."""
    stride = 1
    for length in reversed(shape):
        pos = (flat // stride) % length
        for step, valid in ((-stride, pos > 0), (stride, pos + 1 < length)):
            yield np.where(valid, flat + step, flat), valid
        stride *= length


def _surface(mask):
    # Six-neighbour erosion, border value zero, evaluated only at foreground.
    flat = np.flatnonzero(mask)
    interior = np.ones(len(flat), bool)
    for adj, valid in _faces(flat, mask.shape):
        interior &= valid & mask.ravel()[adj]
    return flat[~interior]


def _owner_map(idx, group):
    order = np.argsort(idx)
    keys = np.r_[idx[order], np.iinfo(np.int64).max]
    ids = np.r_[group[order], -1]

    def owner(flat):
        j = np.searchsorted(keys, flat)
        return np.where(keys[j] == flat, ids[j], -1)

    return owner


def _surface_risk(y, v, sp, idx, group, size, owner):
    """New threshold crossings per edited voxel (clipped at 1).

    Adding a block can introduce new prediction surface points. Deleting
    a block can strand reference surface points that previously had a
    prediction surface within the baseline HD95 distance. Each block is
    considered alone. Crossings measure damage, without crediting repairs.
    """
    ref, pred = _surface(y), _surface(v)

    def coords(flat):
        return np.column_stack(np.unravel_index(flat, y.shape))

    a, b = coords(ref), coords(pred)
    origin = np.minimum(a.min(0), b.min(0))
    ref_xyz, pred_xyz = (a - origin) * sp, (b - origin) * sp
    ref_tree, pred_tree = cKDTree(ref_xyz), cKDTree(pred_xyz)
    ref_dist, nearest = pred_tree.query(ref_xyz)
    pred_dist = ref_tree.query(pred_xyz)[0]
    limit = max(np.percentile(ref_dist, 95), np.percentile(pred_dist, 95))

    dropping = v.ravel()[idx]
    interior = np.ones(len(idx), bool)
    exposed = {}
    for adj, valid in _faces(idx, y.shape):
        same = owner(adj) == group
        occupied = v.ravel()[adj]
        interior &= valid & (occupied | same)
        # A surviving foreground neighbour becomes surface after deletion.
        keep = dropping & valid & occupied & ~same
        for g, point in zip(group[keep], adj[keep]):
            exposed.setdefault(g, set()).add(point)

    fresh = ~dropping & ~interior
    distances = ref_tree.query((coords(idx[fresh]) - origin) * sp)[0]
    count = np.bincount(group[fresh][distances > limit], minlength=len(size))
    pred_owner = owner(pred)
    nearest_owner = pred_owner[nearest]
    possible = np.flatnonzero((ref_dist <= limit) & (nearest_owner >= 0))
    # All previously close surfaces must belong to this one deletion.
    stranded = {}
    for start in range(0, len(possible), 256):
        batch = possible[start:start + 256]
        neighbours = pred_tree.query_ball_point(ref_xyz[batch], limit)
        for i, near in zip(batch, neighbours):
            g = nearest_owner[i]
            if np.all(pred_owner[near] == g):
                stranded.setdefault(g, []).append(i)
    for g, rows in stranded.items():
        if g in exposed:
            points = coords(np.array(list(exposed[g]), dtype=np.int64))
            new_tree = cKDTree((points - origin) * sp)
            count[g] = np.count_nonzero(new_tree.query(ref_xyz[rows])[0] > limit)
        else:
            count[g] = len(rows)
    return np.minimum(1., count / size)


def _branch_risk(y, v, sp, direction, owner, n):
    """Half risk for losing covered skeleton, full risk for any BDR80 loss."""
    skel = skeleton_coordinates(y)
    graph = extract_reference_branches(skel, sp[::-1], direction)
    flat = np.ravel_multi_index(skel.T, y.shape)
    covered = v.ravel()[flat]
    removed_by = np.where(covered, owner(flat), -1)
    risk = np.zeros(n, np.float32)
    risk[removed_by[removed_by >= 0]] = .5
    lost_mm = np.zeros(n, float)
    lost80 = np.zeros(n, np.int32)
    for branch in graph['branches']:
        if branch['exclusion_reason']:
            continue
        edges = branch['edges']
        ids = removed_by[edges]
        if not (ids >= 0).any():
            continue
        lengths = branch['edge_lengths_mm']
        before = covered[edges].astype(float)
        length = branch['length_mm']
        numerator = math.fsum(lengths * before.sum(axis=1) * .5)
        for g in np.unique(ids[ids >= 0]):
            after = before * (ids != g)
            remaining = math.fsum(lengths * after.sum(axis=1) * .5)
            lost_mm[g] += numerator - remaining
            if numerator / length >= .8 and remaining / length < .8:
                risk[g] = 1.
                lost80[g] += 1
    return risk, lost_mm, lost80


def targets(y, v, sp, direction, c):
    """Score disjoint native-grid candidates against one training label.

    y and v are Boolean arrays in zyx order. sp gives zyx millimetres and
    direction is the SimpleITK direction matrix in xyz order. q is the
    fraction of true foreground in a block, for both additions and drops.
    """
    idx = np.asarray(c['idx'], np.int64)
    group = np.asarray(c['group'], np.int64)
    size = np.asarray(c['size'])
    sp = np.asarray(sp, float)
    if np.any(v.ravel()[idx] == np.asarray(c['add'])[group]):
        raise ValueError('Candidate direction does not match the V mask')
    owner = _owner_map(idx, group)
    q = np.bincount(group, weights=y.ravel()[idx], minlength=len(size)) / size
    surface = _surface_risk(y, v, sp, idx, group, size, owner)
    branch, lost_mm, lost80 = _branch_risk(y, v, sp, direction, owner, len(size))
    return dict(q=q.astype(np.float32), surface=surface.astype(np.float32),
                branch=branch, lost_mm=lost_mm.astype(np.float32), lost80=lost80)
