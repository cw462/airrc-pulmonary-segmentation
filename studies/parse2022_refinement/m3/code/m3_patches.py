"""Native M3 wall samples. All coordinates and spacings are in z,y,x order."""
import math

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.special import expit

from evaluation.branch_metrics import extract_reference_branches
from evaluation.skeleton_metrics import skeleton_coordinates
from k4_io import image, paths
from k4_risk import _faces, _owner_map, _surface, _surface_risk


def _xyz(flat, shape):
    return np.column_stack(np.unravel_index(flat, shape))


def _candidates(b, idx, new, sk):
    rows = np.flatnonzero(new)
    flat = idx[rows]
    border = np.zeros(len(rows), bool)
    for adj, valid in _faces(flat, b.shape):
        border |= ~valid | ~b.ravel()[adj]
    on_axis = np.isin(flat, np.ravel_multi_index(sk.T, b.shape))
    rows = rows[border & ~on_axis]
    return rows[np.argsort(idx[rows])].astype(np.int32)


def _paths(sk, sp, direction):
    """Use the same 26-neighbour graph as scoring, on the predicted mask."""
    graph = extract_reference_branches(sk, sp[::-1], direction)
    links = [[] for _ in sk]
    segments = np.arange(len(sk), dtype=np.int32) + len(graph['branches'])
    joint = np.zeros(len(sk), bool)
    for j, branch in enumerate(graph['branches']):
        edges = branch['edges']
        if not len(edges):
            continue
        ids, degree = np.unique(edges, return_counts=True)
        segments[ids] = j
        for tip in ids[degree == 1]:
            node = graph['node_map'][tip]
            if node >= 0 and graph['nodes'][node]['kind'] == 'junction':
                joint[graph['nodes'][node]['members']] = True
        for (a, b), length in zip(edges, branch['edge_lengths_mm']):
            links[a].append((b, length))
            links[b].append((a, length))
    return links, segments, joint


def _frames(b, sk, points, sp, direction):
    mm = sk * sp
    dist, near = cKDTree(mm).query(points * sp)
    nodes, group = np.unique(near, return_inverse=True)
    group = group.ravel().astype(np.int32)
    links, segments, joint = _paths(sk, sp, direction)
    bif = np.full(len(nodes), 20.)
    if joint.any():
        bif = np.minimum(bif, cKDTree(mm[joint]).query(mm[nodes])[0])
    # Distance to the nearest face-connected background centre, as in K4.
    surface = _surface(b)
    shell = np.unique(np.concatenate([adj[ok & ~b.ravel()[adj]]
                                      for adj, ok in _faces(surface, b.shape)]))
    radius = cKDTree(_xyz(shell, b.shape) * sp).query(mm)[0]
    axes = np.zeros((len(nodes), 3))
    extent = np.zeros(len(nodes))
    straight = np.zeros(len(nodes))
    variation = np.zeros(len(nodes))
    for j, root in enumerate(nodes):
        ends = [root, root]
        if not joint[root] and len(links[root]) <= 2:
            for side, (cur, length) in enumerate(links[root]):
                prev = root
                while length < 2.4 and len(links[cur]) == 2 and not joint[cur]:
                    nxt, edge = links[cur][int(links[cur][0][0] == prev)]
                    if nxt == root:
                        break
                    prev, cur = cur, nxt
                    length += edge
                ends[side] = cur
                extent[j] += length
        delta = mm[ends[1]] - mm[ends[0]]
        chord = np.linalg.norm(delta)
        if chord > 0:
            axes[j] = delta / chord
            straight[j] = chord / extent[j]
            variation[j] = np.ptp(radius[[root] + ends])
        else:
            axes[j, 0] = 1.
    axis = axes[group]
    vec = points * sp - mm[near]
    normal = vec - np.sum(vec * axis, axis=1, keepdims=True) * axis
    radial = np.linalg.norm(normal, axis=1)
    safe = ((~joint[near]) & (extent[group] >= 1.6) & (straight[group] >= .72)
            & (radial >= .45 * dist) & (radial > .15))
    # Keep a finite orthogonal frame for unreliable samples, which are flagged.
    bad = radial < 1e-6
    basis = np.eye(3)[np.argmin(np.abs(axis[bad]), axis=1)]
    normal[bad] = np.cross(axis[bad], basis)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    tangent = np.cross(axis, normal)
    geom = np.column_stack((radius[near], bif[group], variation[group], dist,
                            radial, straight[group], extent[group], np.broadcast_to(sp, axis.shape)))
    return axis, tangent, normal, geom, group, segments[near], safe


def _sample(volume, grid):
    return map_coordinates(volume, np.moveaxis(grid, -1, 0), output=np.float32,
                           order=1, mode='nearest', prefilter=False)


def _patches(ct, v, b, points, sp, axis, tangent, normal):
    out = np.empty((len(points), 4, 5, 5, 13), np.float16)
    axial = np.arange(-2, 3)[:, None, None, None] * .8
    side = np.arange(-2, 3)[:, None, None] * .6
    ray = np.arange(-6, 7)[:, None] * .4
    for start in range(0, len(points), 384):
        sl = slice(start, start + 384)
        grid = points[sl, None, None, None, :] + (
            axis[sl, None, None, None, :] * axial +
            tangent[sl, None, None, None, :] * side +
            normal[sl, None, None, None, :] * ray) / sp
        hu = np.clip(_sample(ct, grid), -1000., 1100.)
        occ = _sample(b, grid)
        # Each plane has its own contrast reference, including the one-plane control.
        def mean(mask):
            n = mask.sum((2, 3), keepdims=True)
            total = (hu * mask).sum((2, 3), keepdims=True)
            return np.where(n > 0, total / np.maximum(n, 1), hu.mean((2, 3), keepdims=True))
        lumen = mean(occ > .8)
        bg = mean(occ < .2)
        out[sl, 0] = hu / 500.
        out[sl, 1] = np.clip((hu - bg) / np.maximum(80., np.abs(lumen - bg)), -4., 4.)
        out[sl, 2] = _sample(v, grid)
        out[sl, 3] = occ
    return out


def _wall(y, b, points, normal, sp, radial, safe):
    """One lumen run containing the inward anchor, followed by one outward exit."""
    grid = points[:, None, :] + (normal / sp)[:, None, :] * (np.arange(-6, 7) * .4)[None, :, None]
    valid = safe & ((grid >= 0) & (grid <= np.asarray(y.shape) - 1)).all((1, 2))
    occ = _sample(y, grid)
    inside = occ >= .5
    anchor = np.clip(np.rint(6 - radial / .4).astype(int), 0, 5)
    row = np.arange(len(points))
    valid &= inside[row, anchor] & (_sample(b, grid[row, anchor]) >= .5)
    transitions = inside[:, :-1] & ~inside[:, 1:]
    valid &= (transitions.sum(1) == 1) & ~inside[:, -1]
    j = transitions.argmax(1)
    left, right = occ[row, j], occ[row, j + 1]
    edge = j + (left - .5) / np.maximum(left - right, 1e-6)
    return np.where(valid, np.floor(edge + .5), -1).astype(np.float32)


def _branch(y, b, sp, direction, owner, count):
    """Pool simultaneous hits on each reference branch before testing the 80% threshold."""
    sk = skeleton_coordinates(y)
    graph = extract_reference_branches(sk, sp[::-1], direction)
    flat = np.ravel_multi_index(sk.T, y.shape)
    covered = b.ravel()[flat]
    group = owner(flat)
    hit = group >= 0
    risk = np.zeros(count, np.float32)
    risk[group[hit]] = .5
    for branch in graph['branches']:
        edges = branch['edges']
        if branch['exclusion_reason'] or not hit[edges].any():
            continue
        w = branch['edge_lengths_mm'] * .5
        before = math.fsum(w * covered[edges].sum(1)) / branch['length_mm']
        after = math.fsum(w * (covered[edges] & ~hit[edges]).sum(1)) / branch['length_mm']
        if before >= .8 and after < .8:
            ids = group[edges]
            risk[ids[ids >= 0]] = 1.
    return risk, flat


def _surface_damage(y, b, sp, flat, group, owner, size):
    # K4 checks reference points stranded after deletion and replacement surfaces.
    risk = _surface_risk(y, b, sp, flat, group, size, owner) > 0
    # A deletion can also expose a previously interior, distant prediction.
    pred = _surface(b)
    adjacent = []
    for adj, ok in _faces(flat, b.shape):
        keep = ok & b.ravel()[adj] & (owner(adj) != group)
        adjacent.append(np.column_stack((adj[keep], group[keep])))
    adj, groups = np.concatenate(adjacent).T
    fresh = ~np.isin(adj, pred)
    if fresh.any():
        ref = _surface(y)
        a, c = _xyz(ref, y.shape), _xyz(pred, y.shape)
        origin = np.minimum(a.min(0), c.min(0))
        ref_mm, pred_mm = (a - origin) * sp, (c - origin) * sp
        tree = cKDTree(ref_mm)
        limit = max(np.percentile(tree.query(pred_mm)[0], 95),
                    np.percentile(cKDTree(pred_mm).query(ref_mm)[0], 95))
        distance = tree.query((_xyz(adj[fresh], y.shape) - origin) * sp)[0]
        risk[groups[fresh][distance > limit]] = True
    return risk


def build(i, idx, base, take, x, a, prob):
    """Return one patient, with loc indexing the supplied sparse M2 table.

    tab[51:54] = B probability, B addition utility, A action.
    tab[54:64] = radius, junction distance (cap 20 mm), radius range,
    axis distance, radial distance, straightness, path span, z/y/x spacing.
    """
    files = paths(i)
    v, geo = image(files['v'])
    sp = np.asarray(geo[1][::-1], float)
    if not np.array_equal(base, v.ravel()[idx]):
        raise ValueError('M2 base and native V differ')
    b = v.copy(order='C')
    b.ravel()[idx[take]] ^= True
    sk = np.asarray(skeleton_coordinates(b), np.int32)
    loc = _candidates(b, idx, take & ~base, sk)
    flat = idx[loc].astype(np.int64)
    points = _xyz(flat, b.shape)
    if not len(loc):
        out = dict(loc=loc, patch=np.empty((0, 4, 5, 5, 13), np.float16),
                   tab=np.empty((0, 64), np.float16), group=np.empty(0, np.int32),
                   segment=np.empty(0, np.int32), safe=np.empty(0, bool))
        if i < 64:
            out.update(target=np.empty((0, 4), np.float32), skel=np.empty(0, bool))
        return out
    axis, tangent, normal, geom, group, segment, safe = _frames(b, sk, points, sp, geo[3])
    ct, _ = image(files['ct'], geo, ct=True)
    patch = _patches(ct, v, b, points, sp, axis, tangent, normal)
    del ct
    original = x[loc].astype(np.float32)
    q, far, center = prob[loc].astype(np.float32).T
    risk = original[:, 4] * expit(np.maximum(original[:, 18], original[:, 20]))
    utility = 2*q - .88 - .42*far - .13*risk - .28*original[:, 12] + .08*center
    tab = np.column_stack((original, q, utility, a[loc], geom)).astype(np.float16)
    out = dict(loc=loc, patch=patch, tab=tab, group=group, segment=segment, safe=safe)
    if i < 64:
        y, _ = image(files['gt'], geo)
        size = np.bincount(group)
        owner = _owner_map(flat, group)
        branch, line = _branch(y, b, sp, geo[3], owner, len(size))
        surface = _surface_damage(y, b, sp, flat, group, owner, size)
        wall = _wall(y, b, points, normal, sp, geom[:, 4], safe)
        out['target'] = np.column_stack((~y.ravel()[flat], wall, branch[group],
                                         surface[group])).astype(np.float32)
        out['skel'] = np.isin(flat, line)
    return out
