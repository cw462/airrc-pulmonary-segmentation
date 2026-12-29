"""J3. Edge-conditioned, short/long bidirectional state contrast in 3D.

This file implements a new diagonal selective state-space layer. It does not
assume access to, or alter, the vendor CUDA selective_scan implementation.
No metadata, masks, secondary fields of view or logits are used.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def prefix_affine(a, v):
    """Parallel prefix for h[t] = a[t]*h[t-1] + (1-a[t])*v[t].
    Last dimension is the scan dimension. Leading dims may broadcast.
    a[...,0] must be zero for each line. No cumprod divisions or grid wrapping.
    The equivalent affine-pair composition is (a,b) o (c,d)=(ac, b+a*d).
    """
    if v.shape[-1] < 1 or a.shape[-1] != v.shape[-1]:
        raise ValueError("Mismatched scan length")
    b=(1.-a)*v
    step=1
    while step<v.shape[-1]:
        b=torch.cat((b[...,:step], b[...,step:]+a[...,step:]*b[...,:-step]),dim=-1)
        if 2*step<v.shape[-1]:
            a=torch.cat((a[...,:step], a[...,step:]*a[...,:-step]),dim=-1)
        step*=2
    return b


def line_states(v, key, rate, axis, voxel_mm, short_mm=6.4, long_mm=25.6):
    """All lines of one axis. v, key, rate: BCZYX, with scalar rate per cell.
    Use the *same* undirected edge for both directions. First state at
    either end is its own feature. Return short/long means and long disagreement.
    """
    if axis not in (2,3,4) or not (0 < voxel_mm and 0 < short_mm < long_mm):
        raise ValueError("Invalid grid axis or physical scales")
    v,key,rate=[t.float().movedim(axis,-1) for t in (v,key,rate)]
    # B,1,U,V,L-1. Rates are local, edge cost is shared by both time constants.
    edge=.5*(key[...,1:]-key[...,:-1]).abs().mean(1,keepdim=True)
    step=.5*voxel_mm*(rate[...,1:]+rate[...,:-1])
    a=torch.stack([torch.exp(-edge-step/tau) for tau in (short_mm,long_mm)],1)
    # B,2 directions,2 ranges,1,U,V,L. Each row and plane starts independently.
    pair=torch.stack((a,a.flip(-1)),1)
    init=torch.zeros_like(v[:,None,None,:1,...,:1]).expand(-1,2,2,-1,-1,-1,-1)
    keep=torch.cat((init,pair),-1)
    value=torch.stack((v,v.flip(-1)),1).unsqueeze(2)
    h=prefix_affine(keep,value)
    hf,hr=h[:,0],h[:,1].flip(-1)
    short,long=((hf+hr)*.5).unbind(1)
    gap=(hf[:,1]-hr[:,1]).abs().mean(1,keepdim=True)
    return tuple(t.movedim(-1,axis) for t in (short,long,gap))


class DualRangeSSM(nn.Module):
    """Signed feature differences at fixed physical scales. No additive bias."""
    def __init__(self,channels,grid_stride,width=16):
        super().__init__()
        if grid_stride not in (4,8) or channels<2: raise ValueError("Expected stage 4 or 8")
        self.channels=channels
        self.stride=grid_stride
        self.voxel_mm=.8*grid_stride
        self.width=width
        self.norm=nn.LayerNorm(channels)
        # values (w), pairwise key (4), per-axis speed (3), orientation scores (3).
        self.encode=nn.Conv3d(channels,width+10,1,bias=False)
        self.modulate=nn.Conv3d(width,3*width,1)
        self.write=nn.Conv3d(3*width,channels,1,bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=self.channels:
            raise ValueError("Stage must output the expected B,C,Z,Y,X features")
        # Master weights are FP32. In particular, keep the gradient path from
        # the initially silent 1x1 write to the rate/key projection in FP32.
        with torch.autocast(device_type=x.device.type,enabled=False):
            return self._update(x.float()).to(x.dtype)

    def _update(self,x):
        local=self.norm(x.movedim(1,-1)).movedim(-1,1).contiguous()
        raw=self.encode(local)
        v,key,speed,direction=raw.float().split((self.width,4,3,3),1)
        v=torch.nn.functional.silu(v)
        key=key.tanh()
        rates=.5+speed.sigmoid()
        # Sensitive recurrence and normalization execute in FP32 even under AMP.
        states=[line_states(v,key,rates[:,d:d+1],2+d,self.voxel_mm) for d in range(3)]
        s,l,gap=zip(*states)
        w=(direction.tanh()-torch.cat(gap,dim=1)).softmax(dim=1)
        short=sum(w[:,d:d+1]*s[d] for d in range(3))
        long=sum(w[:,d:d+1]*l[d] for d in range(3))
        across=sum(l)/3.
        # No pure DC path. Uniform features induce no update up to roundoff.
        # The three contrast bands have different natural scales. A 0.1
        # RMS floor caps amplification at 10 and maps true zeros to zero.
        def normalize(t):
            return t*torch.rsqrt(.01+t.square().mean(1,keepdim=True))
        detail=torch.cat([normalize(z) for z in (v-short,short-long,long-across)],dim=1)
        gated=detail*self.modulate(v.to(raw.dtype)).float().sigmoid()
        correction=self.write(gated.to(raw.dtype)).float().tanh()
        scale=x.detach().float().square().mean(dim=1,keepdim=True).sqrt()
        delta=.15*scale*correction
        return x+delta.to(x.dtype)


class AugmentedStage(nn.Module):
    """Physical replacement for stage i, consumed inside the original encoder."""
    def __init__(self,original,channels,stride,checkpointing=True):
        super().__init__()
        self.original=original
        self.ssm=DualRangeSSM(channels,stride)
        self.checkpointing=checkpointing

    def forward(self,*args,**kwargs):
        features=self.original(*args,**kwargs)
        if not isinstance(features,torch.Tensor) or features.ndim!=5:
            raise TypeError("J3 requires a single 5D tensor from this encoder stage")
        if self.checkpointing and self.ssm.training and torch.is_grad_enabled():
            # Non-reentrant checkpointing permits frozen inputs at stage 2.
            return checkpoint(self.ssm,features,use_reentrant=False)
        return self.ssm(features)


@torch.no_grad()
def probe_backbone(net,x):
    """Verify actual internal propagation on the local V. Changes no weights.
    A temporary deterministic spatial probe is applied only to one encoder call.
    Two unperturbed runs bound numerical noise at the deepest features.
    """
    if net.arm!='J3' or net.training:
        raise ValueError("Probe is for J3 in eval mode")
    stages=net._stages()
    encoder=net.student.encoder
    def capture():
        y=encoder(x)
        net.check_encoder(y,x)
        return [z.detach().float().clone() if i>=2 else None for i,z in enumerate(y)]
    def rms(x):
        return float(x.square().mean().sqrt())
    baseline=capture()
    again=capture()
    jitter=[rms(baseline[i]-again[i]) for i in (2,3,4)]
    record={'stride':[4,8,16],'shape':[list(z.shape) for z in baseline[2:]],'rms_noise':jitter,
            'encoder':type(encoder).__qualname__,'sites':{}}
    del again
    for i in (2,3):
        layer=stages[i]
        calls=[]
        def inject(_mod,_args,out):
            calls.append(True)
            # A nonconstant, channel-varying perturbation survives normalization.
            c=torch.arange(out.shape[1],device=out.device).view(1,-1,1,1,1)
            ix=torch.arange(out.size(-1),device=out.device)
            pattern=1.-2.*((c+ix)%2).float()
            amp=out.float().square().mean().sqrt().clamp_min(.01)
            return out+(.08*amp*pattern).to(out.dtype)
        handle=layer.register_forward_hook(inject)
        try:
            changed=capture()
        finally:
            handle.remove()
        if len(calls)!=1: raise RuntimeError('Injected stage must run exactly once')
        diff=[rms(baseline[k]-changed[k]) for k in (2,3,4)]
        if not all(diff[k-2]>max(1.e-9,5.*jitter[k-2]) for k in range(i,5)):
            raise RuntimeError(f'No reliable propagation from stage {i} to deep encoder: {diff}, {jitter}')
        record['sites'][str(i)]=dict(original_type=type(layer.original).__qualname__,
            new_params=sum(p.numel() for p in layer.ssm.parameters()),rms_transfer=diff)
        del changed
    return record
