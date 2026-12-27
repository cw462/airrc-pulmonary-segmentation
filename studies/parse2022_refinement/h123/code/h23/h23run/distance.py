"""H2 training-only signed distances on the post-augmentation 0.8 mm grid.

Each valid foreground voxel uses its nearest valid background voxel centre
and vice versa. The sign is positive in the lumen and negative outside.
Distances are normalized by 2.4 mm and clipped to [-1, 1]. Only observed
distances <= 2.4 mm contribute to regression. Neither padding nor an
unobserved class can create an artificial interface at the crop edge.
"""
import torch
import torch.nn.functional as F


_RADIUS = 3
_LIMIT = _RADIUS ** 2
_AXES = (1, 2, 3, 4)


def _squared_edt(seed):
    """Nearest seed distance squared, in voxel units. Values > 9 map to 10.

    Min-plus along each spatial axis is exact inside the sphere: any offset
    with norm <= 3 has every component in [-3, 3]. Each pass reads the
    previous axis result, never its own partially updated output. Intermediate
    costs are at most 10 + 9, so one byte per voxel suffices. Slicing avoids
    cyclic wrap-around and large 3-D unfold buffers.
    """
    src = (~seed).to(torch.uint8).mul_(_LIMIT + 1)
    for axis in (2, 3, 4):
        n = src.shape[axis]
        dst = src.clone()
        for k in range(1, min(n, _RADIUS + 1)):
            for a, b in ((0, k), (k, 0)):
                write = dst.narrow(axis, a, n - k)
                candidate = src.narrow(axis, b, n - k) + k * k
                torch.minimum(write, candidate, out=write)
        src = dst
    return src


@torch.no_grad()
def _band_target(y, valid):
    fg = valid & (y == 1)
    bg = valid & (y == 0)
    d2 = torch.where(fg, _squared_edt(bg), _squared_edt(fg))
    band = d2 <= _LIMIT
    target = d2.float().clamp_max_(_LIMIT).sqrt_().div_(_RADIUS)
    target.masked_fill_(~(fg | bg), 0.)
    return torch.where(fg, target, -target), fg & band, bg & band


def distance_loss(pred, y, valid, spacing_mm=0.8):
    """Unweighted H2 auxiliary loss and detached scalar diagnostics.

    pred is the unconstrained single-channel distance head. y and valid are
    binary targets and Boolean validity on the same [B,1,Z,Y,X] grid. Average
    Smooth L1(tanh(pred), signed distance / 2.4 mm, beta=0.2) separately over
    inner and outer bands. Average the two means equally, then average crops
    equally. A crop with no observed interface contributes a differentiable
    zero. band_voxels counts the mean number of supervised voxels per crop.
    No inputs other than pred receive gradients.
    """
    if (pred.ndim != 5 or pred.shape[1] != 1 or min(pred.shape) < 1 or
            y.shape != pred.shape or valid.shape != pred.shape):
        raise ValueError("Expected matching nonempty [B,1,Z,Y,X] tensors")
    if valid.dtype != torch.bool or not pred.is_floating_point():
        raise TypeError("Expected Boolean validity and floating-point distance logits")
    if pred.device != y.device or pred.device != valid.device:
        raise ValueError("Distance inputs must share the same device")
    try:
        spacing = tuple(spacing_mm)
    except TypeError:
        spacing = (spacing_mm,)
    if len(spacing) not in (1, 3) or not all(abs(float(s)-.8) <= 1.e-5 for s in spacing):
        raise ValueError("H2 distances require 0.8 mm isotropic working-grid spacing")
    target, inner, outer = _band_target(y, valid)
    with torch.autocast(device_type=pred.device.type, enabled=False):
        error = F.smooth_l1_loss(pred.float().tanh(), target, beta=.2, reduction='none')
        ni, no = inner.sum(_AXES), outer.sum(_AXES)
        li = ((error * inner).sum(_AXES) / ni.clamp_min(1)).mean()
        lo = ((error * outer).sum(_AXES) / no.clamp_min(1)).mean()
        loss = .5 * (li + lo)
    return loss, dict(band_inner=li.detach(), band_outer=lo.detach(),
                      band_voxels=(ni + no).float().mean().detach())
