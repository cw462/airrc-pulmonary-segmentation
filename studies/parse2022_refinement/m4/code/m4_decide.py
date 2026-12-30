"""Freeze patient-balanced cutoffs, then issue prediction-only M4 proposals."""
import numpy as np
from scipy.spatial import cKDTree

from m4_data import out, poolfile, raw, task, xyz, name, js, save_np, log
from m4_guard import decision
from m4_probe import cutoff, diagnostics
from m3_patches import _paths


def _read(mode, f, i, get_pred):
    tag, prob = get_pred(i)
    if tag != task(f, i):
        raise ValueError('M4 predictions and candidate fold differ')
    with np.load(poolfile(tag, i)) as z:
        idx, base, enabled = z['idx'], z['base'], z['enabled']
    if prob.shape != (len(idx), 4) or not np.isfinite(prob).all():
        raise ValueError('Invalid M4 probability array ' + name(i))
    score = decision(base, prob, mode)
    return tag, idx, base, enabled, score, prob


def _calibrate(mode, f, ids, get_pred):
    neg = {'drop': [], 'add': []}
    for i in ids:
        tag, _, base, enabled, score, _ = _read(mode, f, i, get_pred)
        with np.load(poolfile(tag, i)) as z:
            unchanged = enabled & ~z['target']
        for action, mask in [('drop', base), ('add', ~base)]:
            values = score[unchanged & mask]
            if len(values):
                neg[action].append(values)
    return {k: max(floor, cutoff(neg[k])) for k, floor in [('drop', .56), ('add', .44)]}


def _segments(sk, sp):
    # Walk each predicted path from a tip or junction. A new segment begins
    # at each 4.8 mm of arclength. Endpoints and forks use a tighter budget.
    links, branch, joint = _paths(sk, sp, None)
    end = joint | np.array([len(row) != 2 for row in links], dtype=bool)
    group = np.full(len(sk), -1, dtype=int)
    gid = 0
    for start in np.flatnonzero(end):
        for node, distance in links[start]:
            prev = start
            length = distance
            while not end[node] and group[node] == -1:
                group[node] = gid + int(length / 4.8)
                nxt, ds = links[node][int(links[node][0][0] == prev)]
                prev, node = node, nxt
                length += ds
            gid += 1 + int(length / 4.8)
    # Assign each tip to its adjacent stretch, even on long branches with two
    # endpoints. Junctions are protected locally. Cycles lack a starting tip.
    for tip in np.flatnonzero(end & ~joint):
        if len(links[tip]) == 1:
            group[tip] = group[links[tip][0][0]]
    group[joint] = gid + np.arange(joint.sum())
    gid += int(joint.sum())
    rest = group < 0
    group[rest] = gid + branch[rest]
    return group, end


def _rollback(i, tag, idx, base, enabled, score, prob, take, cuts, simulate):
    # Freeze the B plan before testing C's extra actions in the protected band.
    extra = (~enabled & base & (score > max(.85, cuts['drop'] + .05)) &
             (prob[:, 2] < .10) & (prob[:, 3] < .10)) if simulate else np.zeros_like(base)
    pos = np.flatnonzero((take & base) | extra)
    if not len(pos):
        return take, take.copy()
    with np.load(poolfile(tag, i)) as z, np.load(raw(i)) as r:
        shape, sp = z['shape'], r['sp']
        sk = xyz(z['bs'], shape)
        new = xyz(z['extra'], shape) if extra.any() else None
    points = xyz(idx[pos], shape) * sp
    axis_dist, near = cKDTree(sk * sp).query(points)
    groups, ends = _segments(sk, sp)
    local = groups[near]
    tip = ends[near]
    if extra.any():
        margin = cKDTree(new * sp).query(points)[0]
        extra[pos] &= ~tip & (axis_dist > 2.) & (margin > 1.2)
    # Charge the highest predicted core/surface risk once per touched section.
    risk = np.maximum(prob[pos, 2], prob[pos, 3])

    def cancel(mask, limit):
        sections = np.zeros(len(sk), 'f')
        np.maximum.at(sections, near[mask], risk[mask])
        count = np.zeros(len(sk), bool)
        count[near[mask]] = True
        total = np.bincount(groups, weights=sections)
        num = np.bincount(groups, weights=count)
        high = total > limit * num
        high[local[mask & tip & (risk > .5*limit)]] = True
        return high[local]

    blocked = cancel(take[pos], .25)
    take[pos[blocked]] = False
    if extra.any():
        unsafe = blocked | cancel(take[pos] | extra[pos], .10)
        extra[pos[unsafe]] = False
    return take, take | extra


def _summary(rows):
    result = {}
    for action in ('drop', 'add'):
        select = [r for r in rows if r['action'] == action]
        if not select:
            continue
        avg = {}
        for key in select[0]:
            if key.endswith('_pct'):
                vals = [r[key] for r in select if r[key] is not None]
                avg[key] = float(np.mean(vals)) if vals else None
                avg[key + '_n'] = len(vals)
        result[action] = avg
    return result


def run(mode, f, ids_cal, ids_eval, get_pred):
    f = str(f)
    ids_cal, ids_eval = list(ids_cal), list(ids_eval)
    if any(i >= 64 for i in ids_cal) or set(ids_cal) & set(ids_eval):
        raise ValueError('Calibration must use disjoint training patients')
    if any((i >= 64) != (f == '0') for i in ids_eval):
        raise ValueError('Expected development cases only for fold 0')
    directory = out / 'report' / mode
    directory.mkdir(parents=True, exist_ok=True)
    (out / 'pred').mkdir(parents=True, exist_ok=True)
    cuts = _calibrate(mode, f, ids_cal, get_pred)
    log('M4_CUTOFF', mode, f, cuts)
    rows, counts = [], []
    simulate = mode == 'B' and f != '0'
    for i in ids_eval:
        tag, idx, base, enabled, score, prob = _read(mode, f, i, get_pred)
        locked = enabled & (score > np.where(base, cuts['drop'], cuts['add']))
        take = locked.copy()
        other = {}
        if mode == 'B':
            take, c = _rollback(i, tag, idx, base, enabled, score, prob, take, cuts, simulate)
            if simulate:
                other['C'] = c
        group = 'Final' if f == '0' else mode
        save_np(out/'pred'/(group+'_'+name(i)+'.npz'), idx=idx, proposal=take, **other)
        count = dict(case=name(i), proposed_drop=int((take & base).sum()),
                     proposed_add=int((take & ~base).sum()),
                     segment_veto=int((locked & ~take).sum()))
        if simulate:
            count['additional_C'] = int((c & ~take).sum())
        counts.append(count)
        log('M4_PROPOSE', mode, f, count)
        # Labels enter only after prediction for the held-out training fold.
        if f != '0':
            with np.load(poolfile(tag, i)) as z:
                target = z['target']
            for action, mask in [('drop', base), ('add', ~base)]:
                m = enabled & mask
                row = diagnostics(target[m], score[m], locked[m])
                y, a = target[m], take[m]
                row['retained_recall_pct'] = float(100*a[y].mean()) if y.any() else None
                row['retained_error_pct'] = float(100*a[~y].mean()) if (~y).any() else None
                rows.append(dict(case=name(i), action=action, **row))
    result = dict(mode=mode, fold=f, cutoff=cuts, calibration=list(map(name, ids_cal)),
                  evaluation=list(map(name, ids_eval)), counts=counts, rows=rows,
                  mean=_summary(rows),
                  scope='Rank and locked rates before segment rollback. Retained rates after rollback, before connectivity.')
    js(directory/('thresholds_'+f+'.json'), result)
    return result
