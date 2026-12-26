"""Two independent structural variants of the local PARSE2022 VesMamba.
Requires the V90k core used by model_b.py.
"""
import copy
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def resize(x, ref):
    if x.shape[2:] == ref.shape[2:]:
        return x
    return F.interpolate(x, size=ref.shape[2:], mode="trilinear", align_corners=False)


def project(c_in, width):
    return nn.Sequential(nn.Conv3d(c_in, width, 1, bias=False),
                         nn.GroupNorm(4, width), nn.SiLU())


def zero_out(width, c_out):
    op = nn.Conv3d(width, c_out, 1)
    nn.init.zeros_(op.weight)
    nn.init.zeros_(op.bias)
    return op


def base_grid(ref):
    # Grid coordinates are xyz; arrays are zyx. align_corners=False pixel centers.
    axes = [(torch.arange(n, device=ref.device, dtype=torch.float32)+.5)*(2./n)-1.
            for n in ref.shape[2:]]
    grid = torch.stack(torch.meshgrid(*axes, indexing='ij')[::-1], -1)
    return grid[None].expand(ref.size(0), -1, -1, -1, -1)


def sample(v, grid):
    # PyTorch's bilinear mode on a 5D input performs trilinear interpolation.
    return F.grid_sample(v, grid, mode="bilinear", padding_mode="border",
                         align_corners=False)


def shifted_grid(grid, displacement, low):
    scale = grid.new_tensor([2./n for n in low.shape[-3:][::-1]])
    return grid + displacement.movedim(1, -1).float()*scale


class SkipAlignedUp(nn.Module):
    """F2: correct the ordinary projected interpolation in a low-rank feature space."""
    def __init__(self, coarse_c, skip_c, up_c, width=8):
        super().__init__()
        self.low = project(coarse_c, width)
        self.high = project(skip_c, width)
        self.flow = nn.Sequential(nn.Conv3d(2*width, width, 1), nn.SiLU(),
                                  nn.Conv3d(width, width, 3, padding=1, groups=width),
                                  nn.SiLU(), zero_out(width, 3))
        # Do not zero this weight as the difference below already starts at zero.
        self.lift = nn.Conv3d(width, up_c, 1, bias=False)

    def forward(self, current, skip, up):
        if up.size(1) != self.lift.out_channels:
            raise ValueError("Specify actual up_channels=(half,native) for this V core")
        low, high = self.low(current), self.high(skip)
        with torch.autocast(device_type=current.device.type, enabled=False):
            g = base_grid(skip)
            x = low.float()
            start = sample(x, g)
        flow = self.flow(torch.cat([start.to(high.dtype), high], 1))
        with torch.autocast(device_type=current.device.type, enabled=False):
            displacement = .5*flow.float().tanh()
            end = sample(x, shifted_grid(g, displacement, x))
            diff = end-start
        residual = self.lift(diff.to(high.dtype))
        # Compact detached monitoring. Absolute displacement in coarse grid cells.
        with torch.no_grad():
            stats = torch.stack((displacement.abs().mean(),
                                 (displacement.abs() > .475).float().mean()))
        return up + residual.to(up.dtype), stats


class PrototypeContrast(nn.Module):
    """F3: use confident foreground and nearby background from this crop only.
    Each of the 2x2x2 subregions contributes at most one token per class.
    The two classes use independent attention normalizations.
    """
    def __init__(self, channels, width=16):
        super().__init__()
        self.embed = project(channels, width)
        self.mix = nn.Sequential(nn.Conv3d(2*width+2, width, 1, bias=False),
                                 nn.GroupNorm(4, width), nn.SiLU(),
                                 nn.Conv3d(width, width, 3, padding=1, groups=width),
                                 nn.SiLU(), zero_out(width, channels))

    @staticmethod
    def pool(x, w):
        # Both are FP32. Adaptive pooling over eight regions, not across cases.
        def bins(a):
            return F.adaptive_avg_pool3d(a, (2,2,2)).flatten(2).transpose(1,2)
        mass = bins(w)
        tokens = bins(x*w)/mass.clamp_min(1.e-8)
        return F.normalize(tokens, dim=-1, eps=1.e-6), (mass.squeeze(-1)>0)

    @staticmethod
    def attend(q, kv):
        tokens, valid = kv
        sims = torch.bmm(q, tokens.transpose(1,2))
        scores = (sims/.15).masked_fill(~valid[:,None,:], -1.e4)
        weights = scores.softmax(-1)*valid[:,None,:]
        # For an empty bank, all weights stay zero, including under AMP.
        return torch.bmm(weights, tokens), (sims*weights).sum(-1,keepdim=True)

    def forward(self, feat, p, gated):
        x = self.embed(feat)
        with torch.autocast(device_type=x.device.type, enabled=False):
            p = p.detach().float().clamp(0.,1.)
            near = F.max_pool3d(p,3,1,1)
            pos_mask = (p >= .8).float()*p
            neg_mask = ((p <= .2) & (near >= .5)).float()*(1.-p)
            pos, neg = self.pool(x.float(), pos_mask), self.pool(x.float(), neg_mask)
            active = pos[1].any(1) & neg[1].any(1)
            q = F.normalize(x.float().flatten(2).transpose(1,2),dim=-1,eps=1.e-6)
            a, sa = self.attend(q, pos)
            b, sb = self.attend(q, neg)
            def restore(v):
                return v.transpose(1,2).reshape(x.size(0),-1,*x.shape[2:])
            context = torch.cat((x.float(),restore(a-b),restore(sa-sb),p),1)
            scale = .25*near*(.1+.9*4.*p*(1.-p))*active[:,None,None,None,None]
        change = self.mix(context.to(x.dtype)).tanh()
        stats = torch.stack((active.float().mean(), pos[1].float().sum(1).mean(),
                             neg[1].float().sum(1).mean()))
        return gated + (change*scale.to(change.dtype)).to(gated.dtype), stats


def out_channels(layer, default):
    if isinstance(layer, nn.Identity):
        return default
    convs = [m for m in layer.modules() if isinstance(m,(nn.Conv3d,nn.ConvTranspose3d))]
    if not convs:
        raise ValueError("Pass up_channels=(half,native) for custom up-projections")
    return convs[-1].out_channels


class Variant(nn.Module):
    """Uses the same core interface as the repository's model_b.Variant.
    Only the new modules and a trainable copy of the last decoder block/head
    are optimized. The original V tail is used only for the training targets.
    """
    def __init__(self, core, arm, use_checkpoint=True, up_channels=None):
        super().__init__()
        if arm not in ("F2","F3"):
            raise ValueError(arm)
        self.arm = arm
        self.use_checkpoint = use_checkpoint
        self.core = core.requires_grad_(False).eval()
        d = core.decoder
        if len(d.mask_heads)<3 or len(d.decoder_blocks)!=len(d.mask_heads):
            raise ValueError("Need at least three coarse-to-fine V decoder stages")
        q,h,n = [m.in_channels-1 for m in d.mask_heads[-3:]]
        self.student_block = copy.deepcopy(d.decoder_blocks[-1]).requires_grad_(True)
        self.student_mask = copy.deepcopy(d.mask_heads[-1]).requires_grad_(True)
        if arm == "F2":
            if up_channels is None:
                up_channels = (out_channels(d.up_projections[-2],q),
                               out_channels(d.up_projections[-1],h))
            sc = core.encoder_features_per_stage
            self.adapters = nn.ModuleList([SkipAlignedUp(q,sc[1],up_channels[0]),
                                           SkipAlignedUp(h,sc[0],up_channels[1])])
        else:
            self.adapters = nn.ModuleList([PrototypeContrast(q),PrototypeContrast(h)])
        self.train(True)

    @property
    def decoder(self):
        return self.core.decoder

    @property
    def deep_supervision(self):
        return self.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self, enabled):
        self.decoder.deep_supervision = bool(enabled)

    def train(self, mode=True):
        super().train(mode)
        self.core.eval()
        # Fixed running statistics and dropout. Weights still receive gradients.
        self.student_block.eval()
        self.student_mask.eval()
        return self

    def _ckpt(self, fn, *xs):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *xs, use_reentrant=False)
        return fn(*xs)

    @torch.no_grad()
    def _prefix(self,x):
        d = self.decoder
        feats=[]
        for layer in self.core.encoder.stages:
            x=layer(x)
            feats.append(x)
        skips = list(self.core.bsf(feats))
        if len(skips)!=len(d.mask_heads):
            raise ValueError("Check number of V skips and decoder scales")
        cur = self.core.msag(self.core.bottleneck(feats[-1]),skips)
        previous = d.bottleneck_mask(cur)
        logits = []
        for i, skip in enumerate(reversed(skips[2:])):
            up = d.up_projections[i](resize(cur,skip))
            feat = d.decoder_blocks[i](torch.cat([skip,up],1))
            guide = d._foreground_gate_from_logits(resize(previous,feat))
            previous = d.mask_heads[i](torch.cat([feat,guide],1))
            cur = d._feature_gate(feat,previous)
            logits.append(previous)
        return feat, cur, logits, skips[1], skips[0]

    def _tail_stage(self, index, feat, gated, prev, skip, teacher):
        d=self.decoder
        j=index-2
        if not teacher and self.arm=="F3":
            gated, stats = self.adapters[index](feat,d._foreground_gate_from_logits(prev),gated)
        up = d.up_projections[j](resize(gated, skip))
        if not teacher and self.arm=="F2":
            up,stats=self.adapters[index](gated,skip,up)
        last_student = index==1 and not teacher
        block = self.student_block if last_student else d.decoder_blocks[j]
        mask = self.student_mask if last_student else d.mask_heads[j]
        next_feat=block(torch.cat([skip,up],1))
        guide=d._foreground_gate_from_logits(resize(prev,next_feat))
        logits=mask(torch.cat([next_feat,guide],1))
        if teacher:
            stats=logits.new_zeros(())
        if index==0:
            return next_feat, d._feature_gate(next_feat,logits), logits, stats
        return logits,stats

    @torch.no_grad()
    def _teacher(self,feat,gated,prev,half,full):
        f,h,z,_=self._tail_stage(0,feat,gated,prev,half,True)
        logits,_=self._tail_stage(1,f,h,z,full,True)
        return logits[:,1:2].float()-logits[:,:1].float()

    def forward(self, x, return_aux=False):
        feat,gated,coarse,half,full=self._prefix(x)
        if return_aux:
            ref=self._teacher(feat,gated,coarse[-1],half,full)
        f,h,z,s0=self._ckpt(lambda *xs:self._tail_stage(0,*xs,False),
                            feat,gated,coarse[-1],half)
        out,s1=self._ckpt(lambda *xs:self._tail_stage(1,*xs,False),f,h,z,full)
        result = [out,z,*reversed(coarse)] if self.deep_supervision else out
        if not return_aux:
            return result
        return result, dict(teacher=ref,stats=torch.stack((s0.detach(),s1.detach())))

    def parameter_groups(self):
        tail = list(self.student_block.parameters())+list(self.student_mask.parameters())
        return [dict(params=list(self.adapters.parameters()),lr=3.e-4,peak_lr=3.e-4),
                dict(params=tail,lr=1.e-5,peak_lr=1.e-5)]


def optimizer_for(net):
    return torch.optim.AdamW(net.parameter_groups(),weight_decay=1.e-4)


def set_lr(optimizer,step):
    """Call BEFORE each update. step starts from 0, even when V came from 90k."""
    if not (0<=step<10000):
        raise ValueError("Expected a local optimizer step between 0 and 9999")
    factor = ((step+1)/250. if step<250 else
              .1+.45*(1.+math.cos(math.pi*(step+1-250)/9750.)))
    for group in optimizer.param_groups:
        group["lr"]=group["peak_lr"]*factor
