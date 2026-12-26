"""PARSE2022 B1–B4. Adapt the 64³ foreground gate feeding the native decoder."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _resize_like(x, reference):
    size = reference.shape[-3:]
    if size == x.shape[-3:]:
        return x
    return F.interpolate(x, size=size, mode="trilinear", align_corners=False)


def zero_projection(ch, out):
    layer = nn.Conv3d(ch, out, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class TopologyGate(nn.Module):
    """Use centerline support and foreground uncertainty to modify the existing gate."""
    def __init__(self, channels):
        super().__init__()
        self.center = nn.Sequential(nn.Conv3d(channels, 8, 1, bias=False), nn.GroupNorm(2, 8), nn.SiLU(),
                                  nn.Conv3d(8, 8, 3, padding=1, groups=8), nn.SiLU(), nn.Conv3d(8, 1, 1))
        self.mix = nn.Sequential(nn.Conv3d(4, 8, 1), nn.SiLU(), zero_projection(8, 1))

    def forward(self, x, p):
        center = self.center(x)
        c = torch.sigmoid(center.float())
        support = F.max_pool3d(c, 3, 1, 1)
        p = p.float()
        uncertainty = 4*p*(1-p)
        correction = self.mix(torch.cat((p, c, support, uncertainty), 1)).float().tanh()
        # |delta| <= p(1-p), so the revised gate stays in [0, 1].
        return center, correction


class DirectionalContext(nn.Module):
    """Select a direction independently at each encoder location."""
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv3d(channels, 12, 1, bias=False), nn.GroupNorm(3, 12), nn.SiLU())
        self.axes = nn.ModuleList(nn.Conv3d(12, 12, k, padding=tuple(v//2 for v in k), groups=12, bias=False)
                                for k in ((7, 1, 1), (1, 7, 1), (1, 1, 7)))
        self.mix = nn.Conv3d(12, 3, 1)
        self.out = zero_projection(12, channels)

    def forward(self, x):
        v = self.reduce(x)
        w = self.mix(v).float().softmax(1).to(v.dtype)
        h = sum(layer(v)*w[:, j:j+1] for j, layer in enumerate(self.axes))
        return x+self.out(F.silu(h)).to(x.dtype)


class Variant(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        assert arm in ('B1', 'B2', 'B3', 'B4')
        self.core = core
        self.arm = arm
        c = core.encoder_features_per_stage[1]
        self.gate = TopologyGate(c)
        self.direction = DirectionalContext(c) if arm in ('B3', 'B4') else None

    @property
    def decoder(self):
        return self.core.decoder

    def _run(self, fn, *args):
        if self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _decode(self, i, current, skip, previous):
        d = self.decoder
        up = d.up_projections[i](_resize_like(current, skip))
        feat = d.decoder_blocks[i](torch.cat((skip, up), 1))
        prev = d._foreground_gate_from_logits(_resize_like(previous, feat))
        logits = d.mask_heads[i](torch.cat((feat, prev), 1))
        if i == len(d.decoder_blocks) - 2:
            p = d._foreground_gate_from_logits(logits)
            center, adjust = self.gate(feat, p)
            gate = p+p*(1-p)*adjust
            return feat*gate, logits, center, adjust
        return d._feature_gate(feat, logits), logits

    def _native(self, current, skip, previous, adjust):
        d = self.decoder
        up = d.up_projections[-1](_resize_like(current, skip))
        feat = d.decoder_blocks[-1](torch.cat((skip, up), 1))
        p = d._foreground_gate_from_logits(_resize_like(previous, feat))
        guide = p+p*(1-p)*_resize_like(adjust, p)
        return d.mask_heads[-1](torch.cat((feat, guide), 1))

    def forward(self, x, return_aux=False):
        features = []
        for i, stage in enumerate(self.core.encoder.stages):
            x = self._run(stage, x) if i <= 2 else stage(x)
            if i == 1 and self.direction is not None:
                x = self._run(self.direction, x)
            features.append(x)
        skips = self._run(self.core.bsf, features)
        bottle = self.core.bottleneck(features[-1])
        current = self._run(self.core.msag, bottle, skips)
        prev = self.decoder.bottleneck_mask(current)
        outputs = []
        for i, skip in enumerate(reversed(skips)):
            if i == len(skips) - 1:
                prev = self._run(self._native, current, skip, prev, adjust)
            elif i == len(skips) - 2:
                current, prev, center, adjust = self._run(self._decode, i, current, skip, prev)
            else:
                current, prev = self._decode(i, current, skip, prev)
            outputs.append(prev)
        logits = outputs[::-1] if self.decoder.deep_supervision else outputs[-1]
        return (logits, center) if return_aux else logits
