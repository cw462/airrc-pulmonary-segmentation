"""Optional G1D regional direction head. The base G1 and F2plus are unchanged.

Training and inference both use the frozen V teacher logit difference, the
pre-gate 1/4 decoder features and the normalized image. Only direction_loss
needs labels and validity. Channel order: KEEP, ADD foreground, REMOVE foreground.
"""
import torch
from torch import nn
import torch.nn.functional as F

CELL = 16


def _geometry(shape, grid):
    """Equal-width, non-overlapping cells. Pad the last interval if needed."""
    if any(a <= 0 or b <= 0 or a < b for a, b in zip(shape, grid)):
        raise ValueError("Direction grid must fit inside the native prediction")
    size = tuple(((n + g - 1) // g) * g for n, g in zip(shape, grid))
    pad = tuple(j for n, s in zip(reversed(shape), reversed(size)) for j in (0, s - n))
    return size, pad


def _pool(a, grid, pad):
    return F.adaptive_avg_pool3d(F.pad(a, pad) if any(pad) else a, grid)


def _check(scores, teacher):
    if (scores.ndim != 5 or scores.size(1) != 3 or teacher.ndim != 5 or
            teacher.size(1) != 1 or scores.size(0) != teacher.size(0)):
        raise ValueError("Expected Bx3xDxHxW scores and a native Bx1xZxYxX teacher")
    return tuple(scores.shape[-3:])


@torch.no_grad()
def _cues(teacher, image, grid):
    """Local moments, local contrast and their 3x3x3-cell neighborhood context."""
    _, pad = _geometry(teacher.shape[-3:], grid)
    x = image[:, :1].detach().float().clamp(-4., 4.)
    p = teacher.detach().float().sigmoid()
    fraction = _pool(torch.ones_like(p), grid, pad) if any(pad) else 1.
    def avg(a):
        return _pool(a, grid, pad) / fraction
    def smooth(a):
        return F.avg_pool3d(F.pad(a, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, 1)
    mu, q = avg(x), avg(p)
    sd = (avg(x.square()) - mu.square()).clamp_min(0.).sqrt()
    covariance = avg(x * p) - mu * q
    ambiguous = avg(4. * p * (1. - p))
    return torch.cat((mu, sd, q, covariance, ambiguous, mu - smooth(mu),
                      q - smooth(q)), dim=1)


class DirectionHead(nn.Module):
    """Construct with decoder.mask_heads[-3].in_channels - 1 for this V core.

    Common 128^3 input at 0.8 mm gives 8^3 cells of edge 12.8 mm. A zero
    last projection makes the initial correction exactly the identity.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv3d(channels, 16, 1, bias=False), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv3d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.GroupNorm(4, 16), nn.SiLU())
        self.fuse = nn.Sequential(
            nn.Conv3d(16 + 7, 16, 1, bias=False), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv3d(16, 16, 3, padding=1, groups=4), nn.SiLU(),
            nn.Conv3d(16, 3, 1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, feat, teacher, x):
        if (teacher.ndim != 5 or teacher.size(1) != 1 or x.ndim != 5 or x.size(1) < 1 or
                feat.ndim != 5 or not (feat.size(0) == teacher.size(0) == x.size(0)) or
                teacher.shape[-3:] != x.shape[-3:]):
            raise ValueError("Expected aligned native image and teacher and matching feature batch")
        grid = tuple((n + CELL - 1) // CELL for n in teacher.shape[-3:])
        feature = F.adaptive_avg_pool3d(self.project(feat), grid)
        with torch.autocast(device_type=teacher.device.type, enabled=False):
            cues = _cues(teacher, x, grid)
        return self.fuse(torch.cat((feature, cues.to(feature.dtype)), dim=1))


@torch.no_grad()
def _targets(teacher, label, valid, grid):
    """Regional edit demand counts. Ties in the V logit difference are background."""
    if label.shape != teacher.shape or valid.shape != teacher.shape:
        raise ValueError("Label and validity must match the full teacher shape")
    size, pad = _geometry(teacher.shape[-3:], grid)
    cell_vol = 1
    for s, g in zip(size, grid):
        cell_vol *= s // g
    def count(mask):
        return (_pool(mask.float(), grid, pad) * cell_vol).round()
    ok = valid.bool() & ((label == 0) | (label == 1))
    y, v = (label == 1), (teacher.detach() > 0)
    tp = count(ok & y & v)
    fn = count(ok & y & ~v)
    fp = count(ok & ~y & v)
    # Half a voxel prevents zero denominators. An error must outweigh a fraction
    # of the local true-positive support, not all the much larger background.
    raw = torch.cat((.5 + .2 * tp, fn, fp), 1)
    target = raw / raw.sum(1, keepdim=True)
    edited = (fn + fp) > 0
    clean = (count(ok) > 0) & ~edited
    return target, edited, clean


def direction_loss(scores, teacher, label, valid):
    """Soft cross entropy, 3:1 edit vs clean stratum weights per crop.

    Empty strata contribute zero. A simultaneous FP and FN cell can request
    both edits. Its dominant signed direction may cancel without disabling the
    student. Only training code should call this function.
    """
    grid = _check(scores, teacher)
    with torch.autocast(device_type=scores.device.type, enabled=False):
        target, edited, clean = _targets(teacher, label, valid, grid)
        ce = -(target * F.log_softmax(scores.float(), 1)).sum(1, keepdim=True)
        axes = (1, 2, 3, 4)
        def mean_in(mask):
            return ((ce * mask).sum(axes) / mask.sum(axes).clamp_min(1)).mean()
        return .75 * mean_in(edited) + .25 * mean_in(clean)


def apply_direction(z, teacher, scores):
    """Return a corrected native logit difference in FP32. No GT input.

    Rescale only the student increment. Positive increments use 1+0.8(A-R),
    negative ones 1-0.8(A-R), with a shared attenuation above uniform keep
    probability. Bounds [0.08,1.8]; no forced edits or direction reversals.
    """
    grid = _check(scores, teacher)
    if z.shape != teacher.shape:
        raise ValueError("Student and teacher logit differences must have the same shape")
    size, _ = _geometry(z.shape[-3:], grid)
    with torch.autocast(device_type=z.device.type, enabled=False):
        z = z.float()
        delta = z - teacher.detach().float()
        pk, pa, pr = scores.float().softmax(1).split(1, dim=1)
        # Center before interpolation, so zero-initialized logits give exact 1.
        coarse = torch.cat((pa - pr, pk - 1./3.), 1)
        native = F.interpolate(coarse, size=size, mode="trilinear", align_corners=False)
        nz, ny, nx = z.shape[-3:]
        direction, keep = native[:, :, :nz, :ny, :nx].split(1, dim=1)
        atten = 1. - .6 * (1.5 * keep).clamp(0., 1.).square()
        scale = atten * (1. + .8 * torch.where(delta >= 0., direction, -direction))
        # Algebraically teacher + scale * delta. Avoid a subtract/add round trip.
        return z + (scale - 1.) * delta
