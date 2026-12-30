"""M3-B. One-voxel-wide continuation and gap proposals on the post-M3-A mask."""
import math
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from evaluation.branch_metrics import extract_reference_branches
from evaluation.skeleton_metrics import skeleton_coordinates
from k4_io import image, paths
from k4_risk import _owner_map, _surface_risk
from m3_patches import _paths, _sample, _xyz


NEIGHBOURS = np.array([d for d in product((-1, 0, 1), repeat=3) if any(d)])
FEATURE_NAMES = (
    'voxels', 'length_mm', 'span_mm', 'straightness', 'axial_cosine',
    'stem_straightness', 'stem_mm', 'lateral_max_mm', 'lateral_mean_mm',
    'gap', 'touch_fraction', 'contact_mean', 'start_offset_mm', 'end_offset_mm',
    'stem_hu', 'core_mean', 'core_min', 'core_max', 'core_std', 'jump_max',
    'deviation_mean', 'deviation_max', 'contrast_08', 'contrast_16',
    'contrast_16_min', 'bright_contact_mean', 'bright_contact_max',
    'surround_max', 'ring_occupancy', 'axial_contrast_min', 'axial_jump_max',
    'v_fraction', 'a_fraction', 'b_foreground_mean', 'b_foreground_min',
    'b_foreground_max', 'b_far_mean', 'b_far_max', 'b_center_mean', 'b_center_max',
    'h_foreground', 'k_foreground', 'm_foreground', 'v_margin', 'h_margin',
    'k_surface', 'm_utility', 'm_center', 'm_far', 'm_tip', 'm_trust', 'm_node_far',
    'v_neighbours', 'h_neighbours', 'k_neighbours', 'm_neighbours',
)


def _tips(mask, ct, sp, direction):
    """Walk back 3.2 mm without crossing a fork and fit the outgoing chord."""
    sk = skeleton_coordinates(mask)
    links, _, joint = _paths(sk, sp, direction)
    for root, adjacent in enumerate(links):
        if len(adjacent) != 1 or joint[root]:
            continue
        current, length = adjacent[0]
        stem = [root, current]
        while length < 3.2 and not joint[current] and len(links[current]) == 2:
            current, edge = links[current][int(links[current][0][0] == stem[-2])]
            stem.append(current)
            length += edge
        delta = (sk[root] - sk[current]) * sp
        norm = np.linalg.norm(delta)
        if length >= 1.6 and norm >= .75 * length:
            hu = np.median(ct[tuple(sk[stem].T)])
            yield sk[root], delta / norm, norm / length, length, float(hu)


def _best(tip, ids, xyz, mm, values, mask, sp, offsets):
    """Forward DAG. Each path starts against surviving foreground and stops at a gap exit."""
    root, axis, straight, stem_mm, reference = tip
    vec = mm[ids] - root * sp
    along = vec @ axis
    lateral = np.linalg.norm(vec - along[:, None] * axis, axis=1)
    # A 55 degree cone, bounded to a narrow tube. Reject air and large HU jumps.
    keep = ((along >= .574 * np.linalg.norm(vec, axis=1)) & (along > 0) &
            (lateral <= 1.2) & (values[ids] >= -500.) &
            (np.abs(values[ids] - reference) <= 650.))
    if not keep.any():
        return None
    order = np.flatnonzero(keep)
    order = order[np.argsort(along[order], kind='stable')]
    ids, along, lateral = ids[order], along[order], lateral[order]
    pos = xyz[ids]
    nb = pos[:, None] + NEIGHBOURS
    valid = ((nb >= 0) & (nb < mask.shape)).all(2)
    touch = np.zeros(valid.shape, bool)
    touch[valid] = mask[tuple(nb[valid].T)]
    delta, step, unit = offsets
    cosine = unit @ axis
    # The anchor is near the open end of the parent vessel. A foreground
    # contact farther along the same axis marks the opposite bank of a gap.
    offset = (delta @ axis) + along[:, None]
    rear = touch & (cosine <= -.5) & (offset >= -1.2) & (offset <= 2.4)
    ahead = touch & (cosine >= .574)
    bridge = ahead.any(1)
    links = {}
    best = None
    for j, p in enumerate(pos):
        options = []
        if rear[j].any():
            score = np.where(rear[j], -cosine - .25 * step, -np.inf)
            k = int(np.argmax(score))
            options.append((0., 0., (), None, k, reference))
        for k in np.flatnonzero(cosine <= -.5):
            prev = links.get(tuple(nb[j, k]))
            if prev is not None:
                options.append((*prev, k, values[ids[prev[2][-1]]]))
        route = None
        for score, length, chain, last, k, prev_hu in options:
            travel = length + step[k]
            if travel > 4.8 + 1e-6 or (last is not None and last @ unit[k] < .15):
                continue
            # Prefer aligned, radiometrically continuous paths over lateral spreads.
            jump = abs(values[ids[j]] - prev_hu)
            if jump > 550.:
                continue
            cost = .30 * lateral[j] + .0008 * jump + .15 * (1. + cosine[k])
            merit = score - step[k] * cosine[k] - cost
            if route is None or merit > route[0]:
                route = (merit, travel, chain + (j,), unit[k])
        if route is None:
            continue
        if not bridge[j]:
            links[tuple(p)] = route
        rank = route[0] + .8 * bridge[j]
        if best is None or rank > best[0]:
            best = rank, route
    if best is None:
        return None
    rank, (_, length, chain, _) = best
    rows = np.asarray(chain)
    contact = touch[rows].sum(1)
    # Reconstruct the anchor step from the same deterministic preference.
    first = rows[0]
    k = np.argmax(np.where(rear[first], -cosine - .25 * step, -np.inf))
    chord = mm[ids[rows[-1]]] - mm[ids[first]] - delta[k]
    span = np.linalg.norm(chord)
    geom = [len(rows), length, span, span / length, (chord @ axis) / span,
            straight, stem_mm, lateral[rows].max(), lateral[rows].mean(),
            bridge[rows[-1]], (contact > 0).mean(), contact.mean(),
            along[rows[0]], along[rows[-1]]]
    return rank, ids[rows], axis, reference, geom


def _routes(mask, ct, sp, direction, xyz):
    mm = xyz * sp
    tree = cKDTree(mm)
    values = np.clip(ct[tuple(xyz.T)].astype(float), -1000., 1100.)
    delta = NEIGHBOURS * sp
    step = np.linalg.norm(delta, axis=1)
    offsets = delta, step, delta / step[:, None]
    proposals = []
    for tip in _tips(mask, ct, sp, direction):
        ids = np.asarray(sorted(tree.query_ball_point(tip[0] * sp, 4.8 + 1e-6)), int)
        if len(ids):
            route = _best(tip, ids, xyz, mm, values, mask, sp, offsets)
            if route is not None:
                proposals.append(route)
    # Opposing endpoints can nominate the same gap. Keep complete paths only.
    occupied = np.zeros(len(xyz), bool)
    for _, rows, axis, reference, geom in sorted(proposals, key=lambda p: -p[0]):
        if not occupied[rows].any():
            occupied[rows] = True
            yield rows, axis, reference, geom


def _contrast(ct, mask, points, axis, sp, stem):
    """Compare the narrow core to eight neighbouring rays and adjacent sections."""
    u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    angle = np.arange(8)[:, None] * np.pi / 4
    radial = np.cos(angle) * u + np.sin(angle) * w
    axial = np.array([-.8, 0., .8])[:, None] * axis
    probes = np.vstack((np.zeros(3), .8 * radial, 1.6 * radial))
    grid = points[:, None, None, :] + (axial[:, None] + probes) / sp
    sample = np.clip(_sample(ct, grid), -1000., 1100.)
    centers, outer = sample[:, :, 0], sample[:, :, 9:]
    hu, ring = centers[:, 1], outer[:, 1]
    jump = np.abs(np.diff(np.r_[stem, hu]))
    diff = np.abs(hu - stem)
    contrast = centers - outer.mean(2)
    bright = (ring > stem - 80.).mean(1)
    occupancy = _sample(mask, grid[:, 1, 9:])
    return [stem, hu.mean(), hu.min(), hu.max(), hu.std(), jump.max(),
            diff.mean(), diff.max(), (hu - sample[:, 1, 1:9].mean(1)).mean(),
            contrast[:, 1].mean(), contrast[:, 1].min(), bright.mean(), bright.max(),
            ring.max(), occupancy.mean(), contrast.min(), np.abs(np.diff(centers, axis=1)).max()]


def _evidence(x, base, a, prob):
    # q represents a flip. On original V positives the B head scores deletion.
    q, far, center = prob.astype(float).T
    fg = np.where(base, 1. - q, q)
    h, k, m = (base[:, None] ^ (x[:, 1:4] > .5)).mean(0)
    means = x[:, [5, 6, 12, 15, 17, 18, 24, 26, 27, 47, 48, 49, 50]].mean(0, dtype=float)
    return [base.mean(), (base ^ a).mean(), fg.mean(), fg.min(), fg.max(),
            far.mean(), far.max(), center.mean(), center.max(), h, k, m, *means]


def _targets(y, mask, sp, direction, flat, group, size):
    """Measure each full path alone relative to the retracted mask."""
    owner = _owner_map(flat, group)
    precision = np.bincount(group, weights=y.ravel()[flat], minlength=len(size)) / size
    sk = skeleton_coordinates(y)
    graph = extract_reference_branches(sk, sp[::-1], direction)
    covered = mask[tuple(sk.T)]
    who = owner(np.ravel_multi_index(sk.T, y.shape))
    gain = np.zeros(len(size), bool)
    gain[who[who >= 0]] = True
    detected = np.zeros(len(size), bool)
    for br in graph['branches']:
        edges = br['edges']
        ids = who[edges]
        if br['exclusion_reason'] or not (ids >= 0).any():
            continue
        weights = br['edge_lengths_mm'] * .5
        before = covered[edges]
        length = br['length_mm']
        if math.fsum(weights * before.sum(1)) / length >= .8:
            continue
        for g in np.unique(ids[ids >= 0]):
            after = before | (ids == g)
            if math.fsum(weights * after.sum(1)) / length >= .8:
                detected[g] = True
    surface = _surface_risk(y, mask, sp, flat, group, size, owner)
    return np.column_stack((precision, gain, detected, surface)).astype(np.float32)


def build_paths(i, idx, take, x, a, prob, removed):
    """Return disjoint paths indexed into idx. Targets are training-only."""
    files = paths(i)
    mask, geo = image(files['v'])
    mask = np.ascontiguousarray(mask)
    sp = np.asarray(geo[1][::-1], float)
    base = mask.ravel()[idx]
    mask.ravel()[idx[take]] ^= True
    negatives = np.flatnonzero(~mask.ravel()[idx])
    if np.any(removed & ~(take & ~base)):
        raise ValueError('M3-A can only retract B additions')
    mask.ravel()[idx[removed]] = False
    points, records = [], []
    if len(negatives):
        ct, _ = image(files['ct'], geo, ct=True)
        xyz = _xyz(idx[negatives], mask.shape)
        for local, axis, stem, geom in _routes(mask, ct, sp, geo[3], xyz):
            rows = negatives[local]
            features = _contrast(ct, mask, xyz[local], axis, sp, stem)
            prior = _evidence(x[rows], base[rows], a[rows], prob[rows])
            points.append(rows)
            records.append(geom + features + prior)
        del ct
    sizes = np.asarray([len(rows) for rows in points], np.int32)
    rows = np.concatenate(points).astype(np.int32) if points else np.empty(0, np.int32)
    group = np.repeat(np.arange(len(points), dtype=np.int32), sizes)
    features = np.asarray(records, np.float32).reshape(len(points), len(FEATURE_NAMES))
    result = dict(points=rows, group=group, x=features)
    if i < 64:
        if len(points):
            y, _ = image(files['gt'], geo)
            result['target'] = _targets(y, mask, sp, geo[3], idx[rows].astype(np.int64),
                                        group, sizes)
        else:
            result['target'] = np.empty((0, 4), np.float32)
    return result
