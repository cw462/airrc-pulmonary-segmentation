"""Sparse pulmonary-artery supervision for paired PARSE2022 continuations."""
import numpy as np
import torch
from torch.nn import functional as F


def _center_loss(aux, ordered, valid):
    # Max-pool skeleton coordinates directly, without a full-resolution float map.
    grid = aux.shape[-3:]
    stride = tuple(n // d for n, d in zip(valid.shape[-3:], grid))
    pos = np.zeros((len(ordered), 1, *grid), dtype=np.bool_)
    for i, (center, _, _, _) in enumerate(ordered):
        if len(center):
            pos[i, 0][tuple((center // stride).T)] = True
    keep = F.max_pool3d((~valid).float(), stride, stride) == 0
    fg = torch.as_tensor(pos, device=aux.device) & keep
    bg = keep & ~fg
    u = aux.float()
    dims = (1, 2, 3, 4)
    n = fg.sum(dims)
    pos_bce = (F.softplus(-u) * fg).sum(dims) / n.clamp_min(1)
    neg_bce = (F.softplus(u) * bg).sum(dims) / bg.sum(dims).clamp_min(1)
    p = u.sigmoid() * keep
    dice = (2 * (p * fg).sum(dims) + 1e-5) / (p.sum(dims) + n + 1e-5)
    present = n > 0
    term = .25 * (pos_bce + neg_bce) + .5 * (1 - dice)
    return (term * present).sum() / present.sum().clamp_min(1)


def _branch_loss(z, ordered):
    """Equal weight per visible path, trapezoidal integration in physical units."""
    terms = []
    for i, (_, path, spacing, valid) in enumerate(ordered):
        if len(path) < 2:
            continue
        xyz = path[:, :3]
        same = path[:-1, 3] == path[1:, 3]
        inside = valid[tuple(xyz.T)]
        edge = np.linalg.norm(np.diff(xyz, axis=0) * spacing, axis=1)
        edge *= same & inside[:-1] & inside[1:]
        weights = np.zeros(len(path), dtype=np.float32)
        weights[:-1] += .5 * edge
        weights[1:] += .5 * edge
        nonzero = weights > 0
        if not nonzero.any():
            continue
        ids, groups = np.unique(path[nonzero, 3], return_inverse=True)
        lengths = np.bincount(groups, weights=weights[nonzero])
        weights = weights[nonzero] / lengths[groups]
        w = torch.as_tensor(weights, device=z.device, dtype=torch.float32)
        index = torch.as_tensor(groups, device=z.device, dtype=torch.long)
        coords = torch.as_tensor(xyz[nonzero], device=z.device, dtype=torch.long)
        values = z[i, 0][tuple(coords.T)]
        coverage = values.new_zeros(len(ids)).scatter_add(0, index, w * values.detach().sigmoid())
        # Detaching the urgency weight avoids a second gradient on well-covered paths.
        need = (1 - coverage / .85).clamp_min(0)
        terms.append((w * need[index] * F.softplus(-values)).sum() / len(ids))
    return torch.stack(terms).mean() if terms else z.new_zeros(())


def _false_positive_loss(z, labels, valid):
    # One background peak per 4³ cell limits domination by a single false branch.
    background = (labels == 0) & valid
    peaks = F.max_pool3d(z.masked_fill(~background, -1e4), 4, 4).flatten(1)
    hard = peaks.topk(min(256, peaks.shape[1]), sorted=False).values
    return F.softplus(hard).mean()


def extra_loss(z, aux, ordered, step, arm, labels):
    """Add to the unchanged segmentation loss. Step is zero-based."""
    valid = torch.as_tensor(np.stack([item[3] for item in ordered]),
                            dtype=torch.bool, device=z.device)[:, None]
    loss = .05 * _center_loss(aux, ordered, valid)
    if arm in ('B2', 'B4'):
        z = z.float()
        loss = loss + .03 * _branch_loss(z, ordered) + .01 * _false_positive_loss(z, labels, valid)
    return min((step + 1) / 1000., 1.) * loss
