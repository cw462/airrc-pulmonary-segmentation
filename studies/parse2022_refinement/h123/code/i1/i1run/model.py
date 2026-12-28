"""I1 dual-field PA segmentation for the local V90k architecture.

Inputs: x and wide are B,1,Z,Y,X. wide has twice the sample spacing of x.
Both crops share a physical centre. Downsample a genuine 2Z,2Y,2X crop by
averaging 2x2x2 cells. Padding or resizing x cannot provide the outer anatomy.

V interface: five ordered encoder stages, one tensor output per stage, with
centred odd-kernel strided convolutions as in the local 0.8 mm V. A different
feature-grid origin must be verified in the local model before adapting the
offsets below. Keep the original BSF, bottleneck, MSAG and mask-conditioned
upsampling. No reference mask, score, teacher prediction or annotation is used
at inference.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _resize(a, like):
    if a.shape[2:] == like.shape[2:]:
        return a
    return F.interpolate(a, size=like.shape[2:], mode='trilinear', align_corners=False)


def align_wide(context, local, stride, offset=0.):
    """Sample context at local feature centres. All distances are in fine voxels.

    For patch width N, context index j is centred at
    -N/2 + (stride - 1)/2 + j*stride, after edge-aligned cell pooling.
    A centred 3x3x3 V stride chain samples i*stride. Therefore a simple
    central half crop would shift the conditioning by up to 3.5 fine voxels.
    Use separable linear interpolation. No grid-sample backward is required.
    """
    if stride not in (4, 8) or context.ndim != 5 or local.ndim != 5:
        raise ValueError("I1 alignment requires 3D feature grids at 1/4 or 1/8")
    if context.shape[0] != local.shape[0] or any(
            a != 2*b for a,b in zip(context.shape[2:],local.shape[2:])):
        raise ValueError("Wide feature grid must cover twice the local extent")
    out = context
    for axis, length in enumerate(local.shape[2:], 2):
        start = length/2 + (offset - (stride-1)/2)/stride
        index = math.floor(start)
        fraction = start-index
        if index < 0 or index + length + int(fraction > 0.) > out.shape[axis]:
            raise ValueError("Context grid does not cover local feature centres")
        left = out.narrow(axis, index, length)
        if fraction:
            right = out.narrow(axis, index+1, length)
            out = torch.lerp(left, right, fraction)
        else:
            out = left
    return out


def _block(ci, co):
    return nn.Sequential(nn.Conv3d(ci, co, 3, padding=1, bias=False),
                         nn.GroupNorm(4, co), nn.SiLU())


class WideEncoder(nn.Module):
    """Learn edge-aligned context features before extracting the central field."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1,16,2,stride=2,bias=False),
                                  nn.GroupNorm(4,16),nn.SiLU(),_block(16,16))
        self.level8 = nn.Sequential(nn.AvgPool3d(2),_block(16,24))
        self.level16 = nn.Sequential(nn.AvgPool3d(2),_block(24,32),_block(32,32))
        self.global_proj = nn.Conv3d(32,32,1,bias=False)
        self.mix8 = _block(24+32,24)
        self.mix4 = _block(16+24,16)

    def forward(self, wide):
        f4 = self.stem(wide)
        f8 = self.level8(f4)
        f16 = self.level16(f8)
        # The whole outer field contributes even to central output voxels.
        f16 = f16 + self.global_proj(F.adaptive_avg_pool3d(f16, 1))
        c8 = self.mix8(torch.cat((f8,_resize(f16,f8)),1))
        c4 = self.mix4(torch.cat((f4,_resize(c8,f4)),1))
        return c4,c8


class Fusion(nn.Module):
    def __init__(self, local_channels, context_channels, stride):
        super().__init__()
        self.stride = stride
        self.gate = nn.Conv3d(local_channels+context_channels,context_channels,1)
        self.write = nn.Conv3d(context_channels,local_channels,1,bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self, local, outer):
        c = align_wide(outer,local,self.stride)
        g = self.gate(torch.cat((local,c),1)).sigmoid()
        return local + self.write(c*g).to(local.dtype)


def _stage_name(encoder):
    for name in ('stages', 'encoder_stages', 'blocks', 'layers'):
        stages = getattr(encoder,name,None)
        if isinstance(stages,(nn.ModuleList,nn.Sequential)) and len(stages)==5:
            if len({id(m) for m in stages})!=5:
                raise ValueError("V encoder stages must not share module objects")
            return name
    raise ValueError("Unrecognised V.encoder. Identify the five ordered scale stages in "
                     "VesMamba_3d.py and adapt _stage_name. Do not train an unverified prefix.")


class I1(nn.Module):
    """A constant V90k teacher and a separate, selectively unfrozen student."""
    def __init__(self, core, checkpointing=True):
        super().__init__()
        self.core = core.requires_grad_(False).eval()
        self.student = copy.deepcopy(self.core)
        self.checkpointing = bool(checkpointing)
        self.stage_name = _stage_name(self.student.encoder)
        c = tuple(int(v) for v in core.encoder_features_per_stage[:5])
        d = self.decoder
        if len(c)!=5 or any(len(a)!=5 for a in (d.up_projections,d.decoder_blocks,d.mask_heads)) \
                or any(head.out_channels!=2 for head in d.mask_heads):
            raise ValueError("Expected local V five-level binary PA decoder")
        self.context = WideEncoder()
        self.fuse4 = Fusion(c[2],16,4)
        self.fuse8 = Fusion(c[3],24,8)
        self.center = nn.Conv3d(d.mask_heads[-2].in_channels-1,1,1)
        self.sdf = nn.Conv3d(d.mask_heads[-1].in_channels-1,1,1)
        for module in (*self._deep(),*self._tail()):
            module.requires_grad_(True)
        self.train(True)

    @property
    def decoder(self):
        return self.student.decoder

    @property
    def deep_supervision(self):
        return self.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self, flag):
        self.decoder.deep_supervision = bool(flag)

    def _stages(self):
        return getattr(self.student.encoder,self.stage_name)

    def _deep(self):
        s = self._stages()
        return s[3],s[4],self.student.bottleneck,self.student.msag

    def _tail(self):
        d = self.decoder
        return tuple(modules[index] for modules in
                     (d.up_projections,d.decoder_blocks,d.mask_heads) for index in (2,3,4))

    def train(self, mode=True):
        super().train(mode)
        # Updates are controlled by requires_grad. Keep V's buffers and dropout
        # unchanged even in the selectively trainable part of the student.
        self.core.eval()
        self.student.eval()
        return self

    def _ck(self, fn, *args):
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)

    def _encode(self, x, wide):
        c4,c8 = self._ck(self.context,wide)
        stages = self._stages()
        # Retain the local encoder's own stem, transitions and execution order.
        # Only this synchronous student call gets the two scoped hooks. The
        # teacher is a different module and has no context hooks.
        calls = []
        def inject(level, fusion, ctx):
            def apply(_module, _inputs, out):
                if not torch.is_tensor(out) or out.ndim!=5:
                    raise ValueError("I1 expects single-tensor encoder stage outputs")
                calls.append(level)
                return fusion(out,ctx)
            return apply
        handles = []
        try:
            handles.append(stages[2].register_forward_hook(inject(2,self.fuse4,c4)))
            handles.append(stages[3].register_forward_hook(inject(3,self.fuse8,c8)))
            features = self.student.encoder(x)
        finally:
            for handle in handles:
                handle.remove()
        if calls!=[2,3] or not isinstance(features,(list,tuple)) or len(features)!=5:
            raise ValueError("V encoder must execute each fusion stage once and return five skips")
        if any(tuple(t.shape[2:])!=tuple(size//(2**i) for size in x.shape[2:])
               for i,t in enumerate(features)):
            raise ValueError("V spatial scales must be 1, 1/2, 1/4, 1/8, 1/16")
        return features

    def _stage(self, i, cur, prev, skip, want_aux):
        d = self.decoder
        up = d.up_projections[i](_resize(cur,skip))
        decoded = d.decoder_blocks[i](torch.cat((skip,up),1))
        guide = d._foreground_gate_from_logits(_resize(prev,decoded))
        logits = d.mask_heads[i](torch.cat((decoded,guide),1))
        if i==4:
            return (logits,self.sdf(decoded)) if want_aux else (logits,)
        gated = d._feature_gate(decoded,logits)
        if want_aux and i==3:
            return gated,logits,self.center(decoded)
        return gated,logits

    def forward(self, x, wide, return_aux=False):
        if x.ndim!=5 or x.size(1)!=1 or x.shape!=wide.shape or x.device!=wide.device \
                or any(q%16 for q in x.shape[2:]):
            raise ValueError("Use paired B,1,Z,Y,X crops with lengths divisible by 16")
        if return_aux:
            with torch.no_grad():
                ref = self.core(x)
                ref = ref[0] if isinstance(ref,(tuple,list)) else ref
                teacher = ref[:,1:2].float()-ref[:,:1].float()
                del ref
        enc = self._encode(x,wide)
        skips = self._ck(self.student.bsf,enc)
        bottle = self._ck(self.student.bottleneck,enc[-1])
        cur = self._ck(self.student.msag,bottle,skips)
        prev = self.decoder.bottleneck_mask(cur)
        out = []
        for i,skip in enumerate(reversed(skips)):
            # Backward recomputation must use the same stage, not the last loop index.
            def process(*args, index=i):
                return self._stage(index,*args,return_aux)
            result = self._ck(process,cur,prev,skip)
            if i<4:
                cur,prev = result[:2]
                if return_aux and i==3:
                    center = result[2]
            else:
                prev = result[0]
                if return_aux:
                    sdf = result[1]
            out.append(prev)
        logits = out[::-1] if self.deep_supervision else out[-1]
        if return_aux:
            return logits, dict(teacher=teacher,center_logits=center,sdf_logits=sdf)
        return logits

    def groups(self):
        groups = []
        new = self.context,self.fuse4,self.fuse8,self.center,self.sdf
        seen = set()
        for name,modules,lr in (('wide_and_aux',new,2.e-4),
                                ('v_deep',self._deep(),2.e-6),
                                ('v_tail',self._tail(),3.e-6)):
            params = [p for module in modules for p in module.parameters()]
            if not params or any(not p.requires_grad for p in params):
                raise ValueError("Empty or frozen I1 parameter group: "+name)
            for p in params:
                if id(p) in seen:
                    raise ValueError("V shares parameters between training groups")
                seen.add(id(p))
            groups.append(dict(name=name,params=params,lr=lr,peak_lr=lr))
        if seen!={id(p) for p in self.parameters() if p.requires_grad} or \
                any(p.requires_grad for p in self.core.parameters()):
            raise ValueError("I1 optimizer does not match the intended freezing policy")
        return groups

    def compact(self):
        # All fixed parameters and evaluation-only buffers come from the verified V90k.
        return {k:v.detach() for k,v in self.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def restore(self, state):
        own = self.compact()
        if set(own)!=set(state) or any(own[k].shape!=state[k].shape for k in own):
            raise ValueError("I1 trainable checkpoint keys/shapes do not match")
        for k,value in own.items():
            value.copy_(state[k])


def optimizer_for(model):
    return torch.optim.AdamW(model.groups(),weight_decay=1.e-4)


def set_lr(optimizer,step):
    if not 0<=step<10000:
        raise ValueError("Expected local step index 0..9999")
    factor = (step+1)/250 if step<250 else .1+.45*(1.+math.cos(math.pi*(step+1-250)/9750.))
    for group in optimizer.param_groups:
        group['lr'] = factor*group['peak_lr']
