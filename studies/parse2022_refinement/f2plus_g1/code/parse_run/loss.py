"""Native-grid loss shared by F2plus and G1 (PARSE2022).
Teacher, path membership and region selection are training-only, detached targets.
G1 retains the existing loss_f23.py reduction and coefficients.
"""
import numpy as np
import torch
import torch.nn.functional as F


def masked_mean(t, mask):
    axes = (1, 2, 3, 4)
    return ((t * mask).sum(axes) / mask.sum(axes).clamp_min(1)).mean()


def _spacing(x):
    v = np.asarray(x, dtype=np.float64).reshape(-1)
    if v.size == 1:
        v = np.repeat(v, 3)
    if v.size != 3 or not np.isfinite(v).all() or np.min(v) <= 0:
        raise ValueError("Expected positive finite working-grid spacing (z,y,x) in mm")
    return v


@torch.no_grad()
def _dilate_2(m):
    """Exactly 33 discrete Euclidean neighbors, including the center.

    On the 0.8 mm isotropic grid the radius-1.6 mm ball is the 3^3 cube
    plus six axial neighbors at distance 2. No 5^3 unfold is needed.
    """
    hit = F.max_pool3d(m.float(), 3, stride=1, padding=1) > 0
    for dim in (2, 3, 4):
        length = m.size(dim) - 2
        if length > 0:
            hit.narrow(dim, 2, length).logical_or_(m.narrow(dim, 0, length))
            hit.narrow(dim, 0, length).logical_or_(m.narrow(dim, 2, length))
    return hit


@torch.no_grad()
def boundary_band(label, valid, spacing_mm=0.8):
    """Inner and outer GT band. Only an observed opposite-class voxel counts."""
    spacing = _spacing(spacing_mm)
    if not np.allclose(spacing, 0.8, atol=1.e-5, rtol=0):
        raise ValueError("F2plus expects the PARSE 0.8 mm isotropic working grid")
    if label.ndim != 5 or label.shape != valid.shape or label.size(1) != 1:
        raise ValueError("Expected aligned label and validity arrays (B,1,Z,Y,X)")
    fg = valid.bool() & (label == 1)
    bg = valid.bool() & (label == 0)
    return (fg & _dilate_2(bg)) | (bg & _dilate_2(fg))


def _check_coords(xyz, shape):
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Expected an array of (z,y,x) coordinates")
    if np.any(xyz < 0) or np.any(xyz >= np.asarray(shape)):
        raise ValueError("Clip and split paths to the augmented crop before computing loss")


def path_floor(z, t, path, spacing, valid, critical=False):
    """One crop. Arc-length trapezoid averages, then a mean over segment IDs.

    F2plus doubles each near-threshold deficit *before* division by the original
    number of eligible paths. Teacher hard coverage chooses weights only.
    """
    if len(path) < 2:
        return None
    if path.ndim != 2 or path.shape[1] != 4:
        raise ValueError("Expected [z,y,x,segment_id] paths")
    xyz = path[:, :3]
    _check_coords(xyz, valid.shape)
    ok = valid[tuple(xyz.T)]
    edge = np.linalg.norm(np.diff(xyz, axis=0) * np.asarray(spacing), axis=1)
    edge *= ok[:-1] & ok[1:] & (path[:-1, 3] == path[1:, 3])
    weights = np.zeros(len(path), dtype=np.float32)
    weights[:-1] += .5 * edge
    weights[1:] += .5 * edge
    keep = weights > 0
    if not keep.any():
        return None
    ids, groups = np.unique(path[keep, 3], return_inverse=True)
    coeff = weights[keep] / np.bincount(groups, weights=weights[keep])[groups]
    w = torch.as_tensor(coeff, device=z.device, dtype=z.dtype)
    groups = torch.as_tensor(groups, device=z.device, dtype=torch.long)
    idx = tuple(torch.as_tensor(xyz[keep], device=z.device, dtype=torch.long).T)
    def coverage(values):
        return z.new_zeros(len(ids)).scatter_add(0, groups, values.sigmoid() * w)
    teacher = t.detach()[idx]
    deficit = F.relu(coverage(teacher).clamp_max(.85) - coverage(z[idx]))
    if critical:
        # Foreground wins only for strictly positive logit differences.
        # Accumulate just the sparse hard-coverage values in double precision.
        coeff64 = torch.as_tensor(coeff, device=z.device, dtype=torch.float64)
        hard = coeff64.new_zeros(len(ids)).scatter_add(0, groups, (teacher > 0) * coeff64)
        near = (hard >= .8 - 1.e-7) & (hard <= .9 + 1.e-7)
        deficit = deficit * (1. + near.to(z.dtype))
    return deficit.mean()


def refine_loss(outputs, aux, labels, ordered, step, arm, spacing_mm=0.8):
    """Return (base, extra); use base + extra as the entire objective.

    Pass post-augmentation (center, path, spacing_zyx, valid) per training patch.
    step is the zero-based optimizer update index. F2plus boundary BCE starts on
    the first update. All three original protection terms warm up over 1000.
    """
    if arm not in ("F2plus", "G1") or step < 0:
        raise ValueError("Expected F2plus or G1 and a nonnegative local update index")
    logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
    label = labels[0] if isinstance(labels, (tuple, list)) else labels
    if logits.ndim != 5 or logits.size(1) != 2:
        raise ValueError("Expected native V binary logits in N,C,Z,Y,X")
    z = logits[:, 1:2].float() - logits[:, :1].float()
    t = aux["teacher"].detach().float()
    valid = torch.as_tensor(np.stack([o[3] for o in ordered]), device=z.device,
                            dtype=torch.bool)[:, None]
    if not (z.shape == label.shape == valid.shape == t.shape):
        raise ValueError("Inconsistent native output, labels, validity mask or V reference")
    f2 = arm == "F2plus"
    if f2:
        grid = _spacing(spacing_mm)
        if any(not np.allclose(_spacing(o[2]), grid, atol=1.e-5, rtol=0) for o in ordered):
            raise ValueError("Mismatch between expected and actual post-augmentation spacing")
    y = (label == 1).float() * valid
    p = z.sigmoid() * valid
    axes = (1, 2, 3, 4)
    dice = 1. - ((2. * (p * y).sum(axes) + 1.) /
                 (p.sum(axes) + y.sum(axes) + 1.)).mean()
    ce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    bce = masked_mean(ce, valid)
    path_terms, ctr_terms = [], []
    for i, (center, path, spacing, inside) in enumerate(ordered):
        center = np.asarray(center, dtype=np.int64)
        path = np.asarray(path, dtype=np.int64)
        inside = np.asarray(inside, dtype=bool)
        pathloss = path_floor(z[i, 0], t[i, 0], path, spacing, inside, critical=f2)
        if pathloss is not None:
            path_terms.append(pathloss)
        if len(center):
            _check_coords(center, inside.shape)
            ind = (i, 0, *torch.as_tensor(np.ascontiguousarray(center),
                                         device=z.device, dtype=torch.long).T)
            correct = valid[ind] & (y[ind] > 0) & (t[ind] > 0)
            ctr_terms.append((F.relu(t[ind].clamp_max(.25) - z[ind]) * correct).sum()
                             / correct.sum().clamp_min(1))
    def average(ts):
        return torch.stack(ts).mean() if ts else z.new_zeros(())
    tn = valid & (label == 0) & (t >= -2.) & (t <= 0.)
    bg = masked_mean(F.relu(z - t.clamp_min(-.25)), tn)
    warm = min(1., (step + 1) / 1000.)
    extra = warm * (.03 * average(path_terms) + .025 * average(ctr_terms) + .025 * bg)
    if f2:
        extra = extra + .05 * masked_mean(ce, boundary_band(label, valid, grid))
    return dice + .25 * bce, extra
