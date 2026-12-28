"""Training losses for I1, all on the augmented 0.8 mm local crop.

The frozen V90k teacher emits foreground minus background logits. Only the
branch multiplier uses cached hard coverage of the *whole* training branch.
The coverage hinge itself is a differentiable proxy on the visible segment.
The SDF convention follows the project's H2. No test or validation data enters
this module. All calculations that participate in optimization use float32.
"""
from collections.abc import Mapping
import operator

import numpy as np
import torch
import torch.nn.functional as F

_AXES = (1, 2, 3, 4)
_RADIUS = 3   # 3 x 0.8 mm
_MARGIN = .5


def _masked_mean(x, mask):
    """Equal crop weights, no division by zero. An absent class contributes 0."""
    return ((x * mask).sum(_AXES) / mask.sum(_AXES).clamp_min(1)).mean()


def _dice(z, truth, valid):
    p = z.sigmoid() * valid
    return 1. - (2. * (p * truth).sum(_AXES) + 1.) / (
        p.sum(_AXES) + truth.sum(_AXES) + 1.)


def _edt_squared(seed):
    """Separable bounded squared Euclidean distance on the 0.8 mm grid.

    Closest seed farther than 3 voxels or missing gives 10. The largest
    intermediate value is 19, so the temporary tensors can stay uint8.
    No circular shift or padding is used, even on the outermost voxel.
    """
    cost = (~seed).to(torch.uint8).mul_(_RADIUS ** 2 + 1)
    for axis in (2, 3, 4):
        size = cost.size(axis)
        dst = cost.clone()
        for offset in range(1, min(size, _RADIUS+1)):
            for source, target in ((offset, 0), (0, offset)):
                view = dst.narrow(axis, target, size-offset)
                other = cost.narrow(axis, source, size-offset) + offset*offset
                torch.minimum(view, other, out=view)
        cost = dst
    return cost


@torch.no_grad()
def _sdf_target(truth, valid):
    """Signed nearest valid opposite-class centre distance divided by 2.4 mm."""
    fg = valid & (truth == 1)
    bg = valid & (truth == 0)
    dsq = torch.where(fg, _edt_squared(bg), _edt_squared(fg))
    close = dsq <= _RADIUS ** 2
    target = dsq.float().clamp_max_(_RADIUS ** 2).sqrt_().div_(_RADIUS)
    target.masked_fill_(~(fg | bg), 0.)
    return torch.where(fg, target, -target), fg & close, bg & close


def _sdf_loss(pred, truth, valid):
    target, inner, outer = _sdf_target(truth, valid)
    error = F.smooth_l1_loss(pred.tanh(), target, beta=.2, reduction='none')
    inside = _masked_mean(error, inner)
    outside = _masked_mean(error, outer)
    count = (inner | outer).sum(_AXES).float().mean()
    return .5 * (inside + outside), count


def _points(a, columns, shape):
    a = np.asarray(a)
    if not a.size:
        return np.empty((0, columns), dtype=np.int64)
    if (a.ndim != 2 or a.shape[1] != columns or a.dtype.kind not in 'iuf' or
            not np.isfinite(a).all() or
            (a.dtype.kind == 'f' and not np.equal(a, np.floor(a)).all())):
        raise ValueError('Need integer z,y,x coordinates and, for paths, segment_id')
    if (a[:, :3] < 0).any() or (a[:, :3] >= np.asarray(shape)).any():
        raise ValueError('Clip and split paths before passing them to the loss')
    return np.ascontiguousarray(a, dtype=np.int64)


def _spacing_mm(a):
    mm = np.asarray(a, dtype=np.float64).reshape(-1)
    if mm.size == 1:
        mm = np.repeat(mm, 3)
    if mm.size != 3 or not np.allclose(mm, .8, rtol=0., atol=1.e-5):
        raise ValueError('I1 requires a 0.8 mm isotropic working grid')
    return mm


def _branch_terms(z, teacher, truth, path, mm, hard):
    """Per-crop weighted floor and margin on visible GT segments.

    truth is the Boolean foreground after joint augmentation and masking.
    The caller assigns a new segment ID to each crop fragment and copies
    the coverage of its source branch to that ID. No jump across missing
    GT voxels or between segments may add artificial length.
    """
    if not isinstance(hard, Mapping):
        raise TypeError('Pass a mapping from segment IDs to full-branch V90k coverage')
    if len(path) < 2:
        return None
    xyz, ids = path[:, :3], path[:, 3]
    edge = np.linalg.norm(np.diff(xyz, axis=0) * mm, axis=1)
    use = (ids[:-1] == ids[1:]) & (edge > 0)
    if not use.any():
        return None
    unique, groups = np.unique(ids[:-1][use], return_inverse=True)
    if any(int(i) not in hard for i in unique):
        raise ValueError('Missing full-branch V90k hard coverage for a visible segment')
    coverage = np.array([float(hard[int(i)]) for i in unique])
    if not np.isfinite(coverage).all() or (coverage < 0.).any() or (coverage > 1.).any():
        raise ValueError('Hard branch coverage must be in [0,1], not percent')
    critical = torch.as_tensor((coverage >= .8) & (coverage < .9), device=z.device)
    groups = torch.as_tensor(groups, dtype=torch.long, device=z.device)
    starts = torch.as_tensor(np.flatnonzero(use), dtype=torch.long, device=z.device)
    idx = tuple(torch.as_tensor(xyz, dtype=torch.long, device=z.device).T)
    ok = truth[idx]
    lengths = torch.as_tensor(edge[use], dtype=torch.float32, device=z.device)
    lengths = lengths * (ok[starts] & ok[starts+1])

    def sum_by_id(value):
        return z.new_zeros(len(unique)).scatter_add(0, groups, value)

    denom = sum_by_id(lengths)
    present = denom > 0
    count = present.float().sum()
    # Divide by number of visible segments, not sum of w. A crop containing
    # only one critical branch must still receive the threefold multiplier.
    w = (1. + 2. * critical.float()) * present / count.clamp_min(1.)

    def arc_mean(values):
        both = .5 * (values[starts] + values[starts+1])
        return sum_by_id(lengths * both) / denom.clamp_min(1.e-6)

    student = z[idx]
    floor = arc_mean(teacher[idx].sigmoid()).clamp_max(.85)
    gap = F.relu(floor - arc_mean(student.sigmoid()))
    # A wrongly saturated point retains a nonzero logit gradient.
    margin = arc_mean(F.relu(_MARGIN - student))
    return (gap * w).sum(), (margin * w).sum(), count, (critical & present).float().sum()


def _center_aux(z, centers, valid):
    """Half-grid balanced BCE and soft Dice. Exclude mixed padding blocks."""
    inside = F.max_pool3d((~valid).float(), 2, 2) == 0
    pos = (F.max_pool3d(centers.float(), 2, 2) > 0) & inside
    neg = (~pos) & inside
    np_, nn_ = pos.sum(_AXES), neg.sum(_AXES)
    pos_ce = (F.softplus(-z) * pos).sum(_AXES) / np_.clamp_min(1)
    neg_ce = (F.softplus(z) * neg).sum(_AXES) / nn_.clamp_min(1)
    bce = (pos_ce + neg_ce) / (1. + (nn_ > 0).float())
    present = (np_ > 0).float()
    value = .5 * (bce + _dice(z, pos.float(), inside))
    return (value * present).sum() / present.sum().clamp_min(1.), present.sum()


def _keep(z, teacher, fg, bg):
    # Threshold conventions match two-class argmax. A tie belongs to background.
    tp = fg & (teacher > 0.)
    tn = bg & (teacher >= -2.) & (teacher <= 0.)
    return _masked_mean(F.relu(_MARGIN-z), tp), _masked_mean(F.relu(_MARGIN+z), tn)


def refine_loss(outputs, aux, labels, ordered, step):
    """Return base, guard and detached scalar statistics. Optimize base + guard.

    step is the number of already completed optimizer updates (starts at 0).
    ordered[i] contains (points_zyx, ordered_zyx_id, spacing_zyx,
    valid_zyx, full_branch_coverage_by_segment_id) on the transformed crop.
    Coordinates, spacing, validity and coverage metadata live on the CPU.
    """
    k = operator.index(step)
    if k < 0:
        raise ValueError('Negative training step')
    logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    label = labels[0] if isinstance(labels, (list, tuple)) else labels
    if logits.ndim != 5 or logits.size(1) != 2 or logits.size(0) < 1:
        raise ValueError('Expected [B,2,Z,Y,X] segmentation logits')
    spatial = tuple(logits.shape[2:])
    if any(n < 2 or n % 2 for n in spatial) or len(ordered) != logits.size(0):
        raise ValueError('Require even dimensions and one path record per crop')
    shape = (len(ordered), 1, *spatial)
    half = (len(ordered), 1, *(n//2 for n in spatial))
    teacher = aux['teacher'].detach().float()
    centers = aux['center_logits'].float()
    sdf_logits = aux['sdf_logits'].float()
    if (label.shape != shape or teacher.shape != shape or sdf_logits.shape != shape or
            centers.shape != half):
        raise ValueError('Labels, teacher and SDF must be native, center logits half resolution')
    if any(v.device != logits.device for v in (label, teacher, centers, sdf_logits)):
        raise ValueError('All training tensors must be on the same device')
    if any(len(record) != 5 for record in ordered):
        raise ValueError('Missing ordered metadata or whole-branch hard coverage')
    mask = np.stack([np.asarray(item[3], dtype=bool) for item in ordered])
    if mask.shape != (len(ordered), *spatial):
        raise ValueError('Expected a [Z,Y,X] validity map for each crop')

    with torch.autocast(device_type=logits.device.type, enabled=False):
        z = logits[:, 1:2].float() - logits[:, :1].float()
        label = label.detach()
        valid = torch.as_tensor(mask, device=z.device)[:, None] & ((label == 0) | (label == 1))
        fg, bg = valid & (label == 1), valid & (label == 0)
        y = fg.float()
        dice = _dice(z, y, valid).mean()
        bce = _masked_mean(F.binary_cross_entropy_with_logits(z, y, reduction='none'), valid)
        sdf, band_count = _sdf_loss(sdf_logits, y, valid)
        paths = []
        native_center = torch.zeros_like(valid)
        for i, (points, path, spacing, _, hard) in enumerate(ordered):
            points = _points(points, 3, spatial)
            path = _points(path, 4, spatial)
            term = _branch_terms(z[i, 0], teacher[i, 0], fg[i, 0], path,
                                 _spacing_mm(spacing), hard)
            if term is not None:
                paths.append(term)
            if len(points):
                idx = (i, 0, *torch.as_tensor(points, device=z.device, dtype=torch.long).T)
                native_center[idx] = fg[idx]
        if paths:
            floors, margins, counts, critical = torch.stack([torch.stack(t) for t in paths]).T
            active = (counts > 0).float().sum().clamp_min(1.)
            floor, margin = floors.sum()/active, margins.sum()/active
            segments, critical_count = counts.sum(), critical.sum()
        else:
            floor = margin = segments = critical_count = z.new_zeros(())
        branch = .5 * (floor + margin)
        half_center, n_aux = _center_aux(centers, native_center, valid)
        hit = native_center & (teacher > 0.)
        center_floor = _masked_mean(F.relu(_MARGIN - z), hit)
        center = .5 * (half_center + center_floor)
        keep_fg, keep_bg = _keep(z, teacher, fg, bg)
        keep = keep_fg + keep_bg
        warm = min(1., (k+1)/1000.)
        base = dice + .25*bce
        guard = warm * (.05*sdf + .03*branch + .025*center + .03*keep)
        stats = dict(seg_dice_loss=dice, seg_bce=bce, sdf=sdf, band_voxels=band_count,
                     branch=branch, path_floor=floor, path_margin=margin,
                     valid_segments=segments, critical_segments=critical_count,
                     center=center, aux_center=half_center, center_floor=center_floor,
                     aux_valid_patches=n_aux, keep=keep, keep_tp=keep_fg,
                     keep_near_tn=keep_bg, guard_warm=z.new_tensor(warm))
    return base, guard, {key: value.detach() for key, value in stats.items()}
