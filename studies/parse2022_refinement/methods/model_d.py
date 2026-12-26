"""VesMamba residual learning with supervision on undercovered and at-risk branches."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .model_c import Variant as FrozenRefiner, refine_loss as c2_loss
from .model_c import CorrectionHead, opposite_support


def config_for(arm):
    return dict(branch_weight=.03, protection_weight=0. if arm=='D1' else .05,
                warmup_steps=1000, two_scale=arm in ('D3','D4'), foreground_margin=arm=='D4')


def retain_center(z, delta, ordered):
    """Penalize lost logit margin at correctly identified, uncertain center points."""
    penalty = z.new_zeros(())
    count = z.new_zeros(())
    for i, (center, _, _, valid) in enumerate(ordered):
        if not len(center):
            continue
        xyz = torch.as_tensor(center[valid[tuple(center.T)]], device=z.device, dtype=torch.long)
        idx = (i,0,*xyz.T)
        current = z[idx]
        teacher = (current - delta[idx]).detach()
        keep = (teacher >= 0) & (teacher <= 2)
        penalty = penalty + (F.relu(F.softplus(-current)-F.softplus(-teacher))*keep).sum()
        count = count + keep.sum()
    return penalty/count.clamp_min(1)


def margin_loss(z, delta, label, ordered):
    """Apply a fixed margin to teacher errors within two logits of the boundary."""
    teacher = (z - delta).detach()
    valid = torch.as_tensor(np.stack([item[3] for item in ordered]),
                            device=z.device, dtype=torch.bool)[:,None]
    target = label == 1
    miss = (teacher < 0) & (teacher >= -2.) & target & valid
    spill = (teacher >= 0) & (teacher <= 2.) & ~target & valid
    loss_fn = (F.relu(.25-z)*miss).sum() / miss.sum().clamp_min(32)
    loss_fp = (F.relu(.25+z)*spill).sum() / spill.sum().clamp_min(32)
    return .5 * (loss_fn + loss_fp)


class MultiScaleHead(CorrectionHead):
    """Inject half-resolution decoder context into the native-grid correction."""
    def __init__(self, masks):
        super().__init__(masks[-1].in_channels-1)
        self.context = nn.Sequential(nn.Conv3d(masks[-2].in_channels-1,8,1,bias=False),
                                     nn.GroupNorm(2,8), nn.SiLU())

    def forward(self, image, features, logits, coarse):
        p = (logits[:, 1:2].float() - logits[:, :1].float()).sigmoid()
        u = 4*p*(1-p)
        support = opposite_support(p)
        guide = features[:, -1:].float()
        ct = image[:, :1].float().clamp(-4, 4)
        contrast = ct - F.avg_pool3d(ct, 3, stride=1, padding=1, count_include_pad=False)
        embedded = self.project(features[:, :-1])
        context = self.context(coarse[:, :-1])
        embedded = embedded + F.interpolate(context.float(), size=features.shape[-3:],
                                             mode='trilinear', align_corners=False).to(embedded.dtype)
        cues = torch.cat((p, guide, u, support, ct, contrast), 1).to(embedded.dtype)
        r = self.predict(torch.cat((embedded, cues), 1)).float().tanh()
        # Suppression is limited to uncertain margins. A gap between opposing
        # high-confidence predictions has an additional positive allowance.
        bridge = support * (1-p)
        delta = 1.5*u*r + 3.5*bridge*F.relu(r)
        return delta, u, bridge


class Variant(FrozenRefiner):
    def __init__(self, core, arm):
        super().__init__(core)
        self.arm = arm
        if arm in ('D3','D4'):
            self.head = MultiScaleHead(core.decoder.mask_heads)

    def forward(self, x, return_aux=False):
        if self.arm in ('D1','D2'):
            return super().forward(x, return_aux)
        return self.multiscale(x,return_aux)


    def multiscale(self, x, return_aux=False):
        captured = []
        handles = [layer.register_forward_pre_hook(
            lambda module, args: captured.append(args[0])) for layer in self.decoder.mask_heads[-2:]]
        try:
            with torch.no_grad():
                outputs = self.core(x)
        finally:
            for h in handles:
                h.remove()
        deep = isinstance(outputs, (list, tuple))
        native = outputs[0] if deep else outputs
        delta, u, bridge = self.head(x, captured[1], native, captured[0])
        corrected = torch.cat((native[:, :1].float() - .5*delta,
                               native[:, 1:2].float() + .5*delta), dim=1)
        result = [corrected, *outputs[1:]] if deep else corrected
        if return_aux:
            return result, dict(delta=delta, uncertainty=u, bridge=bridge)
        return result


def refine_loss(outputs, aux, labels, ordered, step, arm):
    base, extra = c2_loss(outputs, aux, labels, ordered, step, branch_weight=.03)
    if arm == 'D1':
        return base, extra
    z = outputs[0][:,1:2].float() - outputs[0][:,:1].float()
    warm = min((step+1)/1000., 1.)
    extra = extra + warm * .05 * retain_center(z, aux['delta'], ordered)
    if arm == 'D4':
        extra = extra + warm * .05 * margin_loss(z, aux['delta'], labels[0], ordered)
    return base, extra
