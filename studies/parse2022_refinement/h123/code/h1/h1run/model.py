"""H1. Trainable axial encoder branch + multiscale topology decoder for the local V90k core.
The local five-stage BSF, SGM bottleneck and mask-conditioned decoder are retained.
No label, historical prediction, error cache or auxiliary mask is an inference input.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def resize(x,y):
    if x.shape[2:] == y.shape[2:]:
        return x
    return F.interpolate(x, size=y.shape[2:], mode='trilinear', align_corners=False)


def project(ci,co):
    return nn.Sequential(nn.Conv3d(ci,co,1,bias=False),nn.GroupNorm(4,co),nn.SiLU())


def zero(ci,co):
    op=nn.Conv3d(ci,co,1,bias=False)
    nn.init.zeros_(op.weight)
    return op


def refine(ci,co):
    return nn.Sequential(project(ci,co),nn.Conv3d(co,co,3,padding=1,groups=co,bias=False),
                         nn.GroupNorm(4,co),nn.SiLU(),project(co,co))


class Axis(nn.Module):
    """Independent line attention. Tokens in one line never mix patients or parallel lines."""
    def __init__(self,width,axis,heads=4):
        super().__init__()
        if width%heads or axis not in (2,3,4):
            raise ValueError('Incorrect axial dimensions')
        self.axis,self.heads=axis,heads
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.out=nn.Linear(width,width,bias=False)

    def forward(self,x):
        # B,C,Z,Y,X -> B,other1,other2,L,C
        order=[0]+[k for k in (2,3,4) if k!=self.axis]+[self.axis,1]
        lines=x.permute(order)
        length,width=lines.shape[-2:]
        normed=self.norm(lines.reshape(-1,length,width))
        qkv=self.qkv(normed).reshape(-1,length,3,self.heads,width//self.heads)
        q,k,v=qkv.permute(2,0,3,1,4).unbind(0)
        h=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=False)
        h=self.out(h.transpose(1,2).reshape(-1,length,width)).reshape(lines.shape)
        return x+h.permute([order.index(j) for j in range(5)]).to(x.dtype)


class AxisContext(nn.Module):
    def __init__(self,channels,width=32):
        super().__init__()
        self.proj=project(channels,width)
        self.position=nn.Conv3d(width,width,3,padding=1,groups=width,bias=False)
        self.mix=nn.Sequential(*(Axis(width,a) for a in (2,3,4)),nn.GroupNorm(4,width))
    def forward(self,t):
        x=self.proj(t)
        return self.mix(x+self.position(x))


class H1(nn.Module):
    """Use the original pretrained feature trunk once, with an auxiliary decoder in parallel."""
    def __init__(self,core,checkpointing=True):
        super().__init__()
        self.core=core.requires_grad_(False).eval()
        self.checkpointing=checkpointing
        d=core.decoder
        c=tuple(int(k) for k in core.encoder_features_per_stage[:5])
        if len(c)!=5 or len(d.mask_heads)!=5 or any(m.out_channels!=2 for m in d.mask_heads):
            raise ValueError("H1 expects five encoder skips and five two-channel mask heads")
        self.ax8=AxisContext(c[3])
        self.ax16=AxisContext(c[4])
        self.join8=refine(64,32)
        self.low4=project(c[2],16)
        self.join4=refine(48,24)
        self.low2=project(c[1],12)
        self.join2=refine(36,16)
        self.center=nn.Conv3d(16,1,1)
        self.inject16=zero(32,c[4])
        self.inject8=zero(32,c[3])
        self.inject4=zero(24,c[2])
        self.inject2=zero(16,d.mask_heads[-2].in_channels-1)
        self.pre_native=project(16,4)
        self.inject1=zero(4,d.mask_heads[-1].in_channels-1)
        # Only a copied quarter/half/native tail is optimized. Teacher remains immutable.
        self.projections=copy.deepcopy(d.up_projections[-3:]).requires_grad_(True)
        self.blocks=copy.deepcopy(d.decoder_blocks[-3:]).requires_grad_(True)
        self.heads=copy.deepcopy(d.mask_heads[-3:]).requires_grad_(True)
        self.train(True)

    @property
    def decoder(self):
        # val_v2.validate controls this flag directly on net.decoder.
        return self.core.decoder

    @property
    def deep_supervision(self):
        return self.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self,v):
        self.decoder.deep_supervision=bool(v)

    def train(self,mode=True):
        super().train(mode)
        self.core.eval()
        self.blocks.eval()
        self.heads.eval()
        self.projections.eval()
        return self

    def ck(self,fn,*args):
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)

    @torch.no_grad()
    def encode(self,x,teacher):
        enc=self.core.encoder(x)
        if len(enc)!=5:
            raise ValueError("Expect five original features and a separate bottleneck")
        skips=list(self.core.bsf(enc))
        bottle=self.core.bottleneck(enc[-1])
        ref=None
        if teacher:
            v=self.decoder(self.core.msag(bottle,skips),skips)
            v=v[0] if isinstance(v,(list,tuple)) else v
            ref=v[:,1:2].float()-v[:,:1].float()
        return enc[3],enc[4],skips,bottle,ref

    def context(self,e8,e16,s4,s2):
        u16=self.ax16(e16)
        a8=self.ax8(e8)
        u8=self.join8(torch.cat((a8,resize(u16,a8)),1))
        u4=self.join4(torch.cat((self.low4(s4),resize(u8,s4)),1))
        u2=self.join2(torch.cat((self.low2(s2),resize(u4,s2)),1))
        return u16,u8,u4,u2

    def stage(self,i,cur,prev,skip,topo):
        d=self.decoder
        if i<2:
            up,block,head=d.up_projections[i],d.decoder_blocks[i],d.mask_heads[i]
        else:
            j=i-2
            up,block,head=self.projections[j],self.blocks[j],self.heads[j]
        decoded=block(torch.cat([skip,up(resize(cur,skip))],1))
        if i==3:
            decoded=decoded+self.inject2(topo).to(decoded.dtype)
        elif i==4:
            # Only four low-rank channels are interpolated to full resolution.
            z=self.inject1(resize(self.pre_native(topo),decoded))
            decoded=decoded+z.to(decoded.dtype)
        guide=d._foreground_gate_from_logits(resize(prev,decoded))
        logits=head(torch.cat((decoded,guide),1))
        if i==4:
            return logits
        return d._feature_gate(decoded,logits),logits

    def forward(self,x,return_aux=False):
        e8,e16,skips,bottle,ref=self.encode(x,return_aux)
        u16,u8,u4,u2=self.ck(self.context,e8,e16,skips[2],skips[1])
        for i,value,adapter in ((4,u16,self.inject16),(3,u8,self.inject8),(2,u4,self.inject4)):
            skips[i]=skips[i]+adapter(value).to(skips[i].dtype)
        cur=self.core.msag(bottle,skips)
        prev=self.decoder.bottleneck_mask(cur)
        out=[]
        for i,skip in enumerate(reversed(skips)):
            # Bind i explicitly: backward checkpoint recomputation runs after this loop.
            def stage_fn(*a,index=i):
                return self.stage(index,*a)
            result=self.ck(stage_fn,cur,prev,skip,u2)
            if i<4:
                cur,prev=result
            else:
                prev=result
            out.append(prev)
        result=out[::-1] if self.deep_supervision else out[-1]
        if not return_aux:
            return result
        return result,dict(teacher=ref,center_logits=self.center(u2))

    def groups(self):
        tail=list(self.blocks.parameters())+list(self.projections.parameters())+list(self.heads.parameters())
        tail_ids={id(p) for p in tail}
        new=[p for p in self.parameters() if p.requires_grad and id(p) not in tail_ids]
        if not new or not tail or any(p.requires_grad for p in self.core.parameters()):
            raise ValueError("Invalid H1 gradient policy")
        return [dict(name=name,params=params,lr=lr,peak_lr=lr) for name,params,lr in
                [('context_topology',new,2e-4),('v_tail',tail,3e-6)]]

    def compact(self):
        return {k:v for k,v in self.state_dict().items() if not k.startswith('core.')}

    def restore(self,state):
        if set(state)!=set(self.compact()):
            raise ValueError('H1 checkpoint keys differ from the active architecture')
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
