"""PARSE2022 M4 dual-direction wall correction on frozen M2-B masks."""
import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width))

    def forward(self, x):
        return F.silu(x + self.path(x))


class Net(nn.Module):
    """A: single scale. B0 and B: shared encoder with registered coarse features."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ('A', 'B0', 'B'):
            raise ValueError(mode)
        self.dual = mode != 'A'
        widths = (24, 48, 96, 144)
        self.encoder = nn.ModuleList()
        for i, c in enumerate(widths):
            inp = nn.Conv3d(widths[i-1], c, 2, stride=2, bias=False) if i else (
                nn.Conv3d(7, c, 3, padding=1, bias=False))
            self.encoder.append(nn.Sequential(inp, nn.GroupNorm(8, c), nn.SiLU(), Residual(c)))
        if self.dual:
            self.align = nn.ModuleList(nn.Conv3d(c, c, 1, bias=False) for c in widths[1:])
        self.up = nn.ModuleList(nn.ConvTranspose3d(widths[i+1], widths[i], 2, 2, bias=False)
                                for i in range(3))
        self.decoder = nn.ModuleList(Residual(c) for c in widths[:-1])
        self.out = nn.Conv3d(widths[0], 4, 1)

    def forward(self, fine, coarse):
        x = torch.cat((fine, coarse), dim=0) if self.dual else fine
        x = x.contiguous(memory_format=torch.channels_last_3d)
        skip = []
        for i, enc in enumerate(self.encoder):
            x = enc(x)
            if self.dual:
                a, b = x.chunk(2)
                if i:
                    # Upsample before cropping to align the half-cell at the 6^3 bottleneck.
                    b = self.align[i-1](b)
                    half = b.shape[-1] // 2
                    s = slice(half, 3 * half)
                    b = F.interpolate(b.float(), scale_factor=2, mode='trilinear',
                                      align_corners=False)
                    a = a + b[:, :, s, s, s].to(a.dtype)
                skip.append(a)
            else:
                skip.append(x)
        x = skip[3]
        for i in (2, 1, 0):
            x = self.decoder[i](self.up[i](x) + skip[i])
        return self.out(x[:, :, 8:40, 8:40, 8:40])


def _average(values, mask):
    return (values * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1.)


def _rank(z, targets, valid):
    # Pair each true correction with the strongest wrong action of the same
    # direction among its 26 neighbours. Missing pairs have zero weight.
    positives = valid * targets
    negatives = valid * (1. - targets)
    scores = z.masked_fill(negatives == 0, -torch.inf)
    opponent = F.max_pool3d(scores, 3, stride=1, padding=1)
    paired = positives * torch.isfinite(opponent)
    return _average(F.softplus(opponent - z), paired)


def _coverage(delta, add, drop, batch):
    # Edge fractions already use the full physical branch length. Unobserved
    # points keep their original contributions in coverage.
    c = batch['coverage'].float()
    w = batch['weight'].float()
    index = batch['group'].long().flatten(1)
    edge = batch['edge'].float()

    def pool(x):
        return torch.zeros_like(c).scatter_add_(1, index, (edge * x).flatten(1))

    change = pool(delta)
    editable = pool(add + drop) > 0
    keep = (editable & (w > 0) & (c >= .8)).float()
    deficit = F.relu((c.clamp_max(.85) - c) - change)
    recover = ((c >= .7) & (c < .8) & (pool(add) > 0)).float()
    gap = F.relu((.8 - c) - change)
    return _average(w * deficit, keep) + _average(gap, recover)


def objective(logits, batch, mode):
    """Patient-balanced loss on 32^3 centres. Logits: drop, add, core, damage."""
    z = logits.float()
    gt = batch['gt'].float()
    drop, add = batch['drop'].float(), batch['add'].float()
    valid = torch.stack((drop, add), dim=1)
    targets = torch.stack((1. - gt, gt), dim=1)
    bce = F.binary_cross_entropy_with_logits(z[:, :2], targets, reduction='none')
    loss = _average(bce, valid)

    q_drop, q_add = z[:, :2].sigmoid().unbind(1)
    delta = q_add * add - q_drop * drop
    tp, den = batch['tp'].float(), batch['den'].float()
    dtp = (delta * gt).flatten(1).sum(1)
    dn = delta.flatten(1).sum(1)
    # Exact Dice(B) - Dice(P) without subtracting nearly identical ratios.
    loss = loss + .5 * (2. * (tp * dn / den - dtp) / (den + dn))

    if mode != 'A':
        loss = loss + .2 * _rank(z[:, :2], targets, valid)
    if mode == 'B':
        line = batch['line'].float()
        hits = line * batch['base'].float()
        protect = _average(drop * q_drop, hits)
        core = F.binary_cross_entropy_with_logits(z[:, 2], line, reduction='none')
        core_loss = .5 * (_average(core, line) + _average(core, 1. - line))
        branch = _coverage(delta, add, drop, batch)
        damage = F.binary_cross_entropy_with_logits(
            z[:, 3], batch['risk'].float(), reduction='none')
        loss = loss + .4 * (protect + core_loss) + .6 * branch + .2 * _average(damage, drop + add)
    return loss.mean()
