"""H2/H3 supervision. All targets live on the augmented training crop.

The two native classes are background and PA. The V90k reference is a frozen
native foreground-minus-background logit, never a probability or hard mask.
"""
import operator
from .axes import tangent_targets,tangent_loss
from .distance import distance_loss

import numpy as np
import torch
import torch.nn.functional as F

_AXES = (1, 2, 3, 4)


def _mean_per_crop(value, mask):
    n = mask.sum(_AXES)
    return ((value * mask).sum(_AXES) / n.clamp_min(1)).mean()


def _soft_dice_per_crop(z, y, valid):
    p = z.sigmoid() * valid
    return 1. - (2. * (p * y).sum(_AXES) + 1.) / (
        p.sum(_AXES) + y.sum(_AXES) + 1.)


def _points(a, columns, shape):
    a = np.asarray(a)
    if not a.size:
        return np.empty((0, columns), dtype=np.int64)
    if (a.ndim != 2 or a.shape[1] != columns or
            a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or
            (a.dtype.kind == 'f' and not np.equal(a, np.floor(a)).all())):
        raise ValueError("Need integer z,y,x coordinates and, for paths, segment_id")
    if (a[:, :3] < 0).any() or (a[:, :3] >= np.asarray(shape)).any():
        raise ValueError("Clip coordinates to the augmented patch and split paths first")
    return np.ascontiguousarray(a, dtype=np.int64)


def _step_mm(spacing):
    mm = np.asarray(spacing, dtype=np.float64).reshape(-1)
    if mm.size == 1:
        mm = np.repeat(mm, 3)
    if mm.size != 3 or not np.isfinite(mm).all() or np.min(mm) <= 0:
        raise ValueError("Expected positive finite z,y,x spacing in mm")
    return mm


def _path_floor(z, t, path, mm, valid):
    """Mean hinge per ordered segment, using trapezoidal physical arc lengths."""
    if len(path) < 2:
        return None
    xyz = path[:, :3]
    ok = valid[tuple(xyz.T)]
    same = path[:-1, 3] == path[1:, 3]
    edge = np.linalg.norm(np.diff(xyz, axis=0) * mm, axis=1)
    edge *= ok[:-1] & ok[1:] & same
    weights = np.zeros(len(xyz), dtype=np.float64)
    weights[1:] += .5 * edge
    weights[:-1] += .5 * edge
    use = weights > 0
    if not use.any():
        return None
    ids, groups = np.unique(path[use, 3], return_inverse=True)
    denom = np.bincount(groups, weights=weights[use])
    coeff = torch.as_tensor(weights[use] / denom[groups], device=z.device, dtype=z.dtype)
    seg = torch.as_tensor(groups, device=z.device, dtype=torch.long)
    idx = tuple(torch.as_tensor(xyz[use], device=z.device, dtype=torch.long).T)

    def coverage(logits):
        weighted = logits[idx].sigmoid() * coeff
        return z.new_zeros(len(ids)).scatter_add(0, seg, weighted)

    return F.relu(coverage(t.detach()).clamp_max(.85) - coverage(z)).mean()


def _aux_center_loss(center_logits, full_center, valid):
    """All eight voxels must be valid. Empty-center patches have no auxiliary loss."""
    target = F.max_pool3d(full_center.float(), kernel_size=2, stride=2) > 0
    inside = F.max_pool3d((~valid).float(), kernel_size=2, stride=2) == 0
    pos = target & inside
    neg = (~target) & inside
    npos = pos.sum(_AXES)
    nneg = neg.sum(_AXES)
    # Within each patch use equal total weight for each present class.
    pos_bce = (F.softplus(-center_logits) * pos).sum(_AXES) / npos.clamp_min(1)
    neg_bce = (F.softplus(center_logits) * neg).sum(_AXES) / nneg.clamp_min(1)
    balanced = (pos_bce + neg_bce) / (1. + (nneg > 0).float())
    dice = _soft_dice_per_crop(center_logits, pos.float(), inside)
    present = (npos > 0).float()
    n_patches = present.sum()
    loss = (.5 * (balanced + dice) * present).sum() / n_patches.clamp_min(1.)
    return loss, n_patches


def refine_loss(outputs, aux, labels, ordered, step, arm):
    """Return (base, guard, unweighted detached stats). Optimize base + guard.

    step counts successful updates starting at zero. Each item of ordered is the
    existing data_v2 tuple (centers, ordered_paths, spacing_zyx_mm, valid_zyx).
    Only the finest pair of PA logits receives the segmentation loss.
    """
    k = operator.index(step)
    if k < 0:
        raise ValueError("Negative training step")
    logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    label = labels[0] if isinstance(labels, (list, tuple)) else labels
    if logits.ndim != 5 or logits.size(1) != 2 or logits.size(0) < 1:
        raise ValueError("Expected binary segmentation logits [B,2,Z,Y,X]")
    shape = tuple(logits.shape[2:])
    if len(ordered) != logits.size(0) or any(n < 2 or n % 2 for n in shape):
        raise ValueError("Expected one target tuple per patch and even spatial sizes")
    half = (len(ordered), 1, *(n // 2 for n in shape))
    if arm not in ('H2','H3'):
        raise ValueError('Unknown candidate')
    if arm=='H3' and tuple(aux['center_logits'].shape) != half:
        raise ValueError(f"Expected half-resolution center logits {half}")
    z = logits[:, 1:2].float() - logits[:, :1].float()
    teacher = aux['teacher'].detach().float()
    if arm=='H3' and tuple(aux['orient_logits'].shape)!=(len(ordered),13,*half[2:]):
        raise ValueError('Expected 13 orientation bins at half resolution')
    tangent=[]
    label = label.detach()
    if z.shape != label.shape or z.shape != teacher.shape:
        raise ValueError("Labels, V90k and native logits must use the same crop")
    if any(a.device != z.device for a in (label, teacher)):
        raise ValueError("All training tensors must share the same device")

    # data_v2 supplies validity before its remove-label transform. In particular
    # padded voxels already relabelled as zero must NOT contribute as negatives.
    inside_np = np.stack([np.asarray(item[3], dtype=bool) for item in ordered])
    if inside_np.shape != (len(ordered), *shape):
        raise ValueError("Expected [Z,Y,X] validity per patch")
    valid = torch.as_tensor(inside_np, device=z.device)[:, None]
    y = ((label == 1) & valid).float()
    dice = _soft_dice_per_crop(z, y, valid).mean()
    ce = F.binary_cross_entropy_with_logits(z, y, reduction='none')
    bce = _mean_per_crop(ce, valid)

    paths, centers = [], []
    native_center = torch.zeros_like(valid)
    for i, (points, path, spacing, _) in enumerate(ordered):
        points = _points(points, 3, shape)
        path = _points(path, 4, shape)
        mm=_step_mm(spacing)
        if not np.allclose(mm,.8,rtol=0.,atol=1.e-5):
            raise ValueError("Expected original isotropic 0.8 mm working grid")
        if arm=='H3':
            tangent.append(tangent_targets(path,inside_np[i],mm))
        term = _path_floor(z[i, 0], teacher[i, 0], path, mm, inside_np[i])
        if term is not None:
            paths.append(term)
        if len(points):
            idx = (i, 0, *torch.as_tensor(points, device=z.device, dtype=torch.long).T)
            truth = y[idx] > 0
            native_center[idx] = truth
            t = teacher[idx]
            protect = truth & (t > 0)
            gap = F.relu(t.clamp_max(.25) - z[idx])
            centers.append((gap * protect).sum() / protect.sum().clamp_min(1))

    path_loss = torch.stack(paths).mean() if paths else z.new_zeros(())
    center_loss = torch.stack(centers).mean() if centers else z.new_zeros(())
    tn = valid & (label == 0) & (teacher >= -2.) & (teacher <= 0.)
    bg = _mean_per_crop(F.relu(z - teacher.clamp_min(-.25)), tn)
    warm = min(1., (k + 1) / 1000.)
    stats = dict(seg_dice_loss=dice, seg_bce=bce, path_floor=path_loss, center_floor=center_loss,
                 bg_guard=bg, guard_warm=z.new_tensor(warm))
    if arm=='H2':
        sdf,band=distance_loss(aux['sdf_logits'],y,valid)
        extra=.07*sdf
        stats.update(band,aux_loss=extra)
    else:
        cl,n_aux=_aux_center_loss(aux['center_logits'].float(),native_center,valid)
        orient,bin_stats=tangent_loss(aux['orient_logits'],tangent)
        extra=.025*cl+.012*orient
        stats.update(bin_stats,aux_center=cl,aux_valid_patches=n_aux,aux_loss=extra)
    base=dice+.25*bce
    guard=warm*(.03*path_loss+.025*center_loss+.025*bg+extra)
    return base,guard,{key:value.detach() for key,value in stats.items()}
