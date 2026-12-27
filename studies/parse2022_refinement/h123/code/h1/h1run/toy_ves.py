"""CPU fixture for structural tests of VesMamba adapters.

The encoder, BSF, bottleneck and MSAG are small convolutional substitutes.
This fixture checks interface, shape, gradients and gate behavior only.
It is not a VesMamba implementation for training or benchmarking.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _resize_like(x, reference):
    if x.shape[-3:] == reference.shape[-3:]:
        return x
    return F.interpolate(x, size=reference.shape[-3:], mode="trilinear",
                         align_corners=False)


class _Block(nn.Module):
    """Pointwise channel mixing followed by a depthwise spatial residual."""
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.project = nn.Conv3d(cin, cout, 1, stride=stride, bias=False)
        # At least two channels per group for a batch of one at a 1^3 bottleneck.
        groups = next(k for k in (4, 2, 1) if cout % k == 0 and cout // k >= 2)
        self.spatial = nn.Sequential(
            nn.GroupNorm(groups, cout), nn.SiLU(),
            nn.Conv3d(cout, cout, 3, padding=1, groups=cout, bias=False),
            nn.GroupNorm(groups, cout))

    @property
    def weight(self):
        return self.project.weight

    def forward(self, x):
        x = self.project(x)
        return F.silu(x + self.spatial(x))


class _Encoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.stages = nn.ModuleList(
            _Block(channels[k - 1] if k else 1, c, stride=2 if k else 1)
            for k, c in enumerate(channels))

    def forward(self, x):
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class _SkipRefine(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.filters = nn.ModuleList(
            nn.Conv3d(c, c, 3, padding=1, groups=c, bias=False)
            for c in channels[:-1])

    def forward(self, features):
        return [f + op(f) for f, op in zip(features, self.filters)]


class _BottleneckGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv3d(channels[-2], channels[-1], 1)

    def forward(self, bottle, skips):
        signal = F.adaptive_avg_pool3d(skips[-1], bottle.shape[-3:])
        return bottle * (1. + self.project(signal).sigmoid())


class _Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.deep_supervision = True
        self.foreground_class_index = 1
        self.num_classes = 2
        self.mask_mode = "nnunet_softmax"
        self.bottleneck_mask = nn.Conv3d(channels[-1], 2, 1)
        self.up_projections = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.mask_heads = nn.ModuleList()
        for k in reversed(range(len(channels) - 1)):
            cin, c = channels[k + 1], channels[k]
            self.up_projections.append(nn.Conv3d(cin, c, 1, bias=False))
            self.decoder_blocks.append(_Block(2*c, c))
            self.mask_heads.append(nn.Conv3d(c + 1, 2, 1))

    def _foreground_gate_from_logits(self, logits):
        return logits.softmax(dim=1)[:, 1:2]

    def _feature_gate(self, feature, logits):
        return feature * self._foreground_gate_from_logits(logits)

    def forward(self, bottleneck, features):
        current = bottleneck
        previous = self.bottleneck_mask(current)
        outputs = []
        for i, skip in enumerate(reversed(features)):
            up = self.up_projections[i](_resize_like(current, skip))
            feature = self.decoder_blocks[i](torch.cat((skip, up), 1))
            guide = self._foreground_gate_from_logits(_resize_like(previous, feature))
            previous = self.mask_heads[i](torch.cat((feature, guide), 1))
            current = self._feature_gate(feature, previous)
            outputs.append(previous)
        return outputs[::-1] if self.deep_supervision else outputs[-1]


class ToyVes(nn.Module):
    """Input [B,1,Z,Y,X]. The last channel count denotes the bottleneck.

    Set net.decoder.deep_supervision=False for a single native [B,2,Z,Y,X]
    tensor. Otherwise outputs are ordered from fine to coarse, with one map
    per skip and no separate output for the bottleneck.
    """
    def __init__(self, channels=(8, 16, 24, 32, 32, 32)):
        super().__init__()
        channels = tuple(channels)
        if len(channels) < 3 or any(not isinstance(c, int) or c < 2 for c in channels):
            raise ValueError("Need at least two skip levels and a bottleneck, all with >=2 channels")
        self.encoder_features_per_stage = channels[:-1]
        self.encoder = _Encoder(channels[:-1])
        self.bsf = _SkipRefine(channels)
        self.bottleneck = _Block(channels[-2], channels[-1], stride=2)
        self.msag = _BottleneckGate(channels)
        self.decoder = _Decoder(channels)

    @property
    def deep_supervision(self):
        return self.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self, enabled):
        self.decoder.deep_supervision = bool(enabled)

    def forward(self, x):
        features = self.encoder(x)
        skips = self.bsf(features)
        bottle = self.bottleneck(features[-1])
        return self.decoder(self.msag(bottle, skips), skips)
