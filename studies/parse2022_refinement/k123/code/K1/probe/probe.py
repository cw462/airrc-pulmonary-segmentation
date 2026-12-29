"""Train-only cross-fitted residual signal probe. Uses three frozen masks.
No image loader or model inference here. Use train64.py for the local project.
"""
from dataclasses import dataclass
import numpy as np
from pieces import pieces, near, need


@dataclass
class Candidates:
    idx: np.ndarray
    group: np.ndarray
    add: np.ndarray
    size: np.ndarray
    x: np.ndarray


def extract(ct, v, h, j, spacing):
    # No ground truth, case ID, reference graph or target-dependent features.
    shape = np.asarray(v.shape)
    spacing = np.asarray(spacing, float)
    need(v.ndim == 3 and ct.shape == v.shape == h.shape == j.shape, 'shape mismatch')
    need(spacing.shape == (3,) and np.all(np.isfinite(spacing) & (spacing > 0)), 'spacing')
    need(all(a.dtype == np.bool_ for a in (v, h, j)), 'masks must be boolean')
    ia, idel = np.flatnonzero(j & ~v), np.flatnonzero(v & ~h)
    ga = pieces(ia, v.shape, spacing)
    gd = pieces(idel, v.shape, spacing)
    na = int(ga.max()) + 1 if ga.size else 0
    group = np.r_[ga, gd + na]
    idx = np.r_[ia, idel]
    size = np.bincount(group)
    add = np.arange(len(size)) < na
    center = np.array(np.unravel_index(idx, v.shape)).T
    feats = [np.log1p(size), np.log1p(size * spacing.prod())]

    def pool(x):
        x = np.asarray(x, float)
        avg = np.bincount(group, weights=x, minlength=len(size)) / size
        var = np.bincount(group, weights=x*x, minlength=len(size)) / size - avg*avg
        feats.extend([avg, np.sqrt(np.maximum(0., var))])

    hu = np.clip(ct.ravel()[idx].astype(float), -1100, 1600)
    pool(hu)
    pool(h.ravel()[idx])
    pool(j.ravel()[idx])
    # Physical radii, rounded to the nearest available voxel along each axis.
    for radius in (1.6, 3.2, 6.4):
        offset = np.diag(np.maximum(1, np.rint(radius / spacing).astype(int)))
        q = np.clip(center[:, None, :] + np.r_[offset, -offset], 0, shape-1)
        loc = tuple(q.transpose(2, 0, 1))
        side = np.clip(ct[loc].astype(float), -1100, 1600)
        occ = v[loc].astype(float)
        pool(hu - side.mean(1))
        pool(side.std(1))
        pool(np.minimum(side[:, :3], side[:, 3:]).max(1) - hu)
        pool(occ.mean(1))
        pool((occ[:, :3] * occ[:, 3:]).sum(1))
    x = np.column_stack(feats).astype(np.float32)
    need(np.isfinite(x).all(), 'nonfinite CT context')
    return Candidates(idx, group, add, size, x)


def train_targets(c, v, y, spacing, gt_center_indices):
    """Returns action utility per voxel and two direction-specific risk labels."""
    need(y.shape == v.shape and y.dtype == np.bool_, 'label shape or dtype')
    den = int(y.sum() + v.sum())
    need(den > 0, 'empty case')
    d = 2.*np.count_nonzero(v & y) / den
    gt = y.ravel()[c.idx]
    is_add = c.add[c.group]
    def frac(t):
        return np.bincount(c.group, weights=t.astype(float), minlength=len(c.size)) / c.size
    u = np.where(c.add, 1., -1.) * (2.*frac(gt) - d)
    far_bad = np.zeros(len(gt), bool)
    negative_add = is_add & ~gt
    far_bad[negative_add] = ~near(y, c.idx[negative_add], spacing)
    hit = (~is_add) & np.isin(c.idx, gt_center_indices)
    risk = np.where(c.add, frac(far_bad), (frac(hit)>0).astype(float))
    return np.column_stack([u, risk])


def fit_predict(train, held, steps=80):
    """train is (candidate, targets) per patient, held is candidates only."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    predictions = [np.zeros((len(c.size), 2), float) for c in held]
    for direction in (True, False):
        inputs, outputs, weights = [], [], []
        for c, t in train:
            sub = c.add == direction
            if not sub.any():
                continue
            inputs.append(c.x[sub])
            outputs.append(t[sub])
            # Within each direction each source patient has equal total weight.
            weights.append(c.size[sub] / c.size[sub].sum())
        if not inputs:
            for pred, c in zip(predictions, held):
                pred[c.add == direction] = [-2., 1.]
            continue
        x, y, w = map(np.concatenate, (inputs, outputs, weights))
        for col in range(2):
            model = HistGradientBoostingRegressor(
                max_iter=steps, learning_rate=.06, max_leaf_nodes=15,
                l2_regularization=2., min_samples_leaf=30,
                early_stopping=False, random_state=2026)
            model.fit(x, y[:, col], sample_weight=w/w.mean())
            for pred, c in zip(predictions, held):
                sub = c.add == direction
                if sub.any():
                    pred[sub, col] = model.predict(c.x[sub])
    return predictions


def actions(c, outputs, seed):
    need(outputs.shape == (len(c.size), 2) and np.isfinite(outputs).all(), 'invalid predictions')
    u, risk = outputs.T
    good = u > 0.
    keep = good & (risk < np.where(c.add, .20, .05))
    # Paired negative control. Equal numbers of actions in each direction and
    # exact size, not guaranteed independent if a size stratum has one action.
    rng = np.random.default_rng(seed)
    matched = np.zeros_like(keep)
    for sign in (True, False):
        for size in np.unique(c.size[c.add == sign]):
            ix = np.flatnonzero((c.add == sign) & (c.size == size))
            matched[ix] = rng.permutation(keep[ix])
    return dict(V90k=np.zeros_like(keep), all_edits=np.ones_like(keep),
                matched=matched, utility=good, add_only=keep & c.add,
                drop_only=keep & ~c.add, protected=keep)


def apply(v, c, take):
    need(take.dtype == np.bool_ and take.shape == c.size.shape, 'invalid action')
    z = v.copy(order='C')
    z.ravel()[c.idx[take[c.group]]] ^= True
    return z


def folds(n, k=4):
    need(n > 0 and n % k == 0 and k >= 2, 'fold size')
    return np.array_split(np.random.default_rng(2026).permutation(n), k)
