"""Native-resolution, bounded residual correction for the PARSE2022 VesMamba."""
from itertools import product
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .loss_b import _branch_loss, _center_loss


def branch_loss(outputs, aux, ordered, step):
    """C1 uses the B1 gate and adds path supervision to the segmentation loss."""
    z = outputs[0][:, 1:2].float() - outputs[0][:, :1].float()
    valid = torch.as_tensor(np.stack([item[3] for item in ordered]),
                            dtype=torch.bool, device=z.device)[:, None]
    extra = .05 * _center_loss(aux, ordered, valid) + .03 * _branch_loss(z, ordered)
    return min((step + 1) / 1000., 1.) * extra


# One direction from each opposite pair of neighbors.
DIRECTIONS = [d for d in product((-1, 0, 1), repeat=3) if d > (0, 0, 0)]


@torch.no_grad()
def opposite_support(p):
    """Maximum paired vessel support two voxels away along 13 lines."""
    padded = F.pad(p, (2, 2, 2, 2, 2, 2))
    nz, ny, nx = p.shape[-3:]
    def offset(z, y, x):
        return padded[..., z:z+nz, y:y+ny, x:x+nx]
    support = torch.zeros_like(p)
    for z, y, x in DIRECTIONS:
        first = offset(2+2*z, 2+2*y, 2+2*x)
        second = offset(2-2*z, 2-2*y, 2-2*x)
        torch.maximum(support, torch.minimum(first, second), out=support)
    return support


class CorrectionHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Sequential(nn.Conv3d(channels, 8, 1, bias=False),
                                     nn.GroupNorm(2, 8), nn.SiLU())
        self.predict = nn.Sequential(
            nn.Conv3d(14, 12, 1), nn.SiLU(),
            nn.Conv3d(12, 12, 3, padding=1, groups=3), nn.SiLU(),
            nn.Conv3d(12, 1, 1))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, image, features, logits):
        p = (logits[:, 1:2].float() - logits[:, :1].float()).sigmoid()
        u = 4*p*(1-p)
        support = opposite_support(p)
        guide = features[:, -1:].float()
        ct = image[:, :1].float().clamp(-4, 4)
        contrast = ct - F.avg_pool3d(ct, 3, stride=1, padding=1, count_include_pad=False)
        embedded = self.project(features[:, :-1])
        cues = torch.cat((p, guide, u, support, ct, contrast), 1).to(embedded.dtype)
        r = self.predict(torch.cat((embedded, cues), 1)).float().tanh()
        # Suppression is limited to uncertain margins. A gap between opposing
        # high-confidence predictions has an additional positive allowance.
        bridge = support * (1-p)
        delta = 1.5*u*r + 3.5*bridge*F.relu(r)
        return delta, u, bridge


class Variant(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core.eval().requires_grad_(False)
        self.head = CorrectionHead(core.decoder.mask_heads[-1].in_channels-1)

    @property
    def decoder(self):
        return self.core.decoder

    def train(self, mode=True):
        super().train(mode)
        self.core.eval()
        return self

    def forward(self, x, return_aux=False):
        captured = []
        handle = self.decoder.mask_heads[-1].register_forward_pre_hook(
            lambda module, args: captured.append(args[0]))
        try:
            with torch.no_grad():
                outputs = self.core(x)
        finally:
            handle.remove()
        deep = isinstance(outputs, (list, tuple))
        native = outputs[0] if deep else outputs
        delta, u, bridge = self.head(x, captured[0], native)
        corrected = torch.cat((native[:, :1].float() - .5*delta,
                               native[:, 1:2].float() + .5*delta), dim=1)
        result = [corrected, *outputs[1:]] if deep else corrected
        if return_aux:
            return result, dict(delta=delta, uncertainty=u, bridge=bridge)
        return result


def refine_loss(outputs, aux, labels, ordered, step, branch_weight=.02):
    logits = outputs[0]
    z = logits[:, 1:2].float() - logits[:, :1].float()
    valid = torch.as_tensor(np.stack([item[3] for item in ordered]),
                            device=z.device, dtype=torch.bool)[:, None]
    y = (labels[0] == 1).float() * valid
    p = z.sigmoid() * valid
    dice = 1 - (2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
    roi = (aux['uncertainty'] + aux['bridge']) * valid
    ce = F.binary_cross_entropy_with_logits(z, y, reduction='none')
    scale = roi.sum().clamp_min(1.)
    base = dice + .25 * (roi*ce).sum()/scale
    branch = _branch_loss(z, ordered)
    shrink = (roi*aux['delta'].square()).sum()/scale
    extra = .01*shrink + branch_weight*min((step+1)/1000., 1.)*branch
    return base, extra
