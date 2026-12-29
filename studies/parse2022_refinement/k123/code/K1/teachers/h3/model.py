"""Independent H2/H3 networks for the local VesMamba_3d V90k.
A single frozen prefix per crop. No previous candidate or GT is an inference input.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .axes import along_lines, line_kernels


def resize(x, like):
    return x if x.shape[-3:]==like.shape[-3:] else F.interpolate(
        x, size=like.shape[-3:],mode='trilinear',align_corners=False)


def conv(ci,co):
    return nn.Sequential(nn.Conv3d(ci,co,1,bias=False),nn.GroupNorm(4,co),nn.SiLU())


def local(c,dilation=1):
    return nn.Sequential(nn.Conv3d(c,c,3,padding=dilation,dilation=dilation,groups=c,bias=False),
                         nn.GroupNorm(4,c),nn.SiLU(),conv(c,c))


def zero(ci,co):
    layer=nn.Conv3d(ci,co,1,bias=False)
    nn.init.zeros_(layer.weight)
    return layer


def pack8(x):
    """Group all 2x2x2 native samples into ordered channels. Do not average the phases."""
    b,c,z,y,w=x.shape
    if any(k%2 for k in (z,y,w)):
        raise ValueError("H2 needs even input dimensions")
    return (x.reshape(b,c,z//2,2,y//2,2,w//2,2)
            .permute(0,1,3,5,7,2,4,6).reshape(b,8*c,z//2,y//2,w//2))


def unpack8(x):
    b,c,z,y,w=x.shape
    if c%8: raise ValueError('Require 8 channels for each output feature')
    return (x.reshape(b,c//8,2,2,2,z,y,w)
            .permute(0,1,5,2,6,3,7,4).reshape(b,c//8,2*z,2*y,2*w))


class SurfaceBranch(nn.Module):
    """H2: CT, fine pre-BSF features and decoded features meet on a phase-preserving grid."""
    def __init__(self,raw,quarter,half,native):
        super().__init__()
        self.shallow=conv(raw,4)
        self.dec=conv(native,4)
        self.quarter=conv(quarter,12)
        self.half_map=conv(half,12)
        self.mix=conv(8*(3+4+4)+24,32)
        self.local=local(32,1)
        self.context=local(32,2)
        self.distance=nn.Conv3d(32,8,1)
        self.phases=nn.Conv3d(32,8*4,1)
        # Five native channels: four learned features and the predicted signed field.
        self.inject=zero(5,native)

    def forward(self,x,raw,quarter,half,decoded):
        ct=x[:,:1].float()
        d3=ct-F.avg_pool3d(ct,3,1,1,count_include_pad=False)
        d5=ct-F.avg_pool3d(ct,5,1,2,count_include_pad=False)
        fine=pack8(torch.cat([ct,d3,d5,self.shallow(raw).float(),self.dec(decoded).float()],1))
        if fine.shape[2:]!=half.shape[2:]:
            raise ValueError("The last two decoder scales must have stride two")
        features=self.mix(torch.cat((fine,resize(self.quarter(quarter),half),self.half_map(half)),1))
        features=features+self.local(features)
        features=features+self.context(features)
        field=unpack8(self.distance(features))
        spatial=unpack8(self.phases(features))
        signal=torch.cat([spatial,field.tanh()],1)
        return decoded+self.inject(signal).to(decoded.dtype),field


class TubeBranch(nn.Module):
    """H3: signed feature update from an ungated path around the original mask gates."""
    def __init__(self,quarter,half,skip,native):
        super().__init__()
        self.q=conv(quarter,16)
        self.h=conv(half,12)
        self.s=conv(skip,8)
        self.input=conv(36,24)
        self.context=local(24)
        self.dir=nn.Conv3d(24,13,1)
        self.values=nn.Conv3d(24,2,1,bias=False)
        self.register_buffer('bank',line_kernels(2),persistent=False)
        self.fuse=nn.Sequential(conv(24+2*4,16),local(16))
        self.center=nn.Conv3d(16,1,1)
        self.inject_half=zero(16,half)
        self.compact=conv(16,4)
        self.inject_full=zero(4,native)

    def forward(self,quarter,half,skip):
        # Both quarter and half inputs are decoded features from BEFORE mask multiplication.
        h=self.input(torch.cat([resize(self.q(quarter),half),self.h(half),self.s(skip)],1))
        h=h+self.context(h)
        logits=self.dir(h)
        prob=logits.float().softmax(1)
        values=self.values(h)
        f1=along_lines(values,prob,self.bank,1)
        f2=along_lines(values,prob,self.bank,2)
        hidden=self.fuse(torch.cat([h,f1,f2],1))
        return self.inject_half(hidden),self.compact(hidden),logits,hidden


class Candidate(nn.Module):
    """The teacher prefix is evaluated once, the small reference tail only during training."""
    def __init__(self,core,arm,checkpointing=True):
        super().__init__()
        if arm not in ('H2','H3'): raise ValueError("H2 or H3 required")
        self.core=core.requires_grad_(False).eval()
        self.arm=arm
        self.checkpointing=checkpointing
        d=core.decoder
        c=tuple(int(k) for k in core.encoder_features_per_stage[:5])
        if len(c)!=5 or len(d.mask_heads)!=5 or any(m.out_channels!=2 for m in d.mask_heads):
            raise ValueError('Expect V90k five scales, two output channels')
        q,h,n=[m.in_channels-1 for m in d.mask_heads[-3:]]
        self.first=3 if arm=='H2' else 2
        self.up=copy.deepcopy(d.up_projections[self.first:]).requires_grad_(True)
        self.blocks=copy.deepcopy(d.decoder_blocks[self.first:]).requires_grad_(True)
        self.heads=copy.deepcopy(d.mask_heads[self.first:]).requires_grad_(True)
        self.branch=SurfaceBranch(c[0],q,h,n) if arm=='H2' else TubeBranch(q,h,c[1],n)
        self.train()

    @property
    def decoder(self):
        return self.core.decoder

    @property
    def deep_supervision(self):
        return self.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self,value):
        self.decoder.deep_supervision=bool(value)

    def train(self,mode=True):
        super().train(mode)
        self.core.eval()
        for module in (self.up,self.blocks,self.heads):
            module.eval()
        return self

    def ck(self,fn,*args):
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)

    def stage(self,i,cur,prev,skip,student):
        d=self.decoder
        if student:
            j=i-self.first
            up,block,head=self.up[j],self.blocks[j],self.heads[j]
        else:
            up,block,head=d.up_projections[i],d.decoder_blocks[i],d.mask_heads[i]
        decoded=block(torch.cat([skip,up(resize(cur,skip))],1))
        guide=d._foreground_gate_from_logits(resize(prev,decoded))
        seg=head(torch.cat([decoded,guide],1))
        return d._feature_gate(decoded,seg),seg,decoded

    @torch.no_grad()
    def prefix(self,x,want_teacher):
        enc=self.core.encoder(x)
        if len(enc)!=5: raise ValueError('Expected five encoder scales preceding V bottleneck')
        s=list(self.core.bsf(enc))
        cur=self.core.msag(self.core.bottleneck(enc[-1]),s)
        d=self.decoder
        prev=d.bottleneck_mask(cur)
        outputs=[]
        for i in range(self.first):
            cur,prev,ungated=self.stage(i,cur,prev,s[4-i],False)
            outputs.append(prev)
        ref=None
        if want_teacher:
            c,p=cur,prev
            for i in range(self.first,5):
                c,p,_=self.stage(i,c,p,s[4-i],False)
            ref=p[:,1:2].float()-p[:,:1].float()
        return s[:3],enc[0],cur,prev,ungated,outputs,ref

    def _quarter(self,cur,prev,skip):
        return self.stage(2,cur,prev,skip,True)

    def _half(self,cur,prev,skip):
        return self.stage(3,cur,prev,skip,True)

    def native(self,x,raw,quarter,half,cur,prev,skip,bypass):
        decoded=self.blocks[-1](torch.cat([skip,self.up[-1](resize(cur,skip))],1))
        if self.arm=='H2':
            decoded,field=self.branch(x,raw,quarter,half,decoded)
        else:
            decoded=decoded+self.branch.inject_full(resize(bypass,decoded)).to(decoded.dtype)
            field=None
        guide=self.decoder._foreground_gate_from_logits(resize(prev,decoded))
        return self.heads[-1](torch.cat([decoded,guide],1)),field

    def forward(self,x,return_aux=False):
        skips,raw,cur,prev,q,outputs,ref=self.prefix(x,return_aux)
        detail={}
        if self.arm=='H3':
            cur,prev,q=self.ck(self._quarter,cur,prev,skips[2])
            outputs.append(prev)
        cur,prev,h=self.ck(self._half,cur,prev,skips[1])
        outputs.append(prev)
        bypass=None
        if self.arm=='H3':
            residual,bypass,axes,hidden=self.ck(self.branch,q,h,skips[1])
            cur=cur+residual.to(cur.dtype)  # after the original V mask gate
            if return_aux:
                detail.update(orient_logits=axes,center_logits=self.branch.center(hidden))
        z,field=self.ck(self.native,x,raw,q,h,cur,prev,skips[0],bypass)
        outputs.append(z)
        result=outputs[::-1] if self.deep_supervision else z
        if not return_aux: return result
        if self.arm=='H2': detail['sdf_logits']=field
        return result,dict(teacher=ref,**detail)

    def groups(self):
        tail=[*self.up.parameters(),*self.blocks.parameters(),*self.heads.parameters()]
        new=list(self.branch.parameters())
        assert len(set(map(id,tail+new)))==len(tail+new)
        assert set(map(id,tail+new))=={id(p) for p in self.parameters() if p.requires_grad}
        return [dict(name=name,params=params,lr=lr,peak_lr=lr)
                for name,params,lr in [('new_branch',new,2.e-4),('v_tail',tail,3.e-6)]]

    def compact(self):
        return {k:v for k,v in self.state_dict().items() if not k.startswith('core.')}

    def restore(self,state):
        if set(state)!=set(self.compact()):
            raise ValueError('Checkpoint keys differ from active architecture')
        own=self.state_dict()
        own.update(state)
        self.load_state_dict(own,strict=True)


def optimizer_for(model):
    return torch.optim.AdamW(model.groups(),weight_decay=1.e-4)


def set_lr(optimizer,step):
    if not 0<=step<10000:
        raise ValueError('Expected local step index 0..9999')
    factor=(step+1)/250 if step<250 else .1+.45*(1.+math.cos(math.pi*(step+1-250)/9750.))
    for g in optimizer.param_groups:
        g['lr']=factor*g['peak_lr']
