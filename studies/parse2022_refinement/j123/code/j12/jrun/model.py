"""Single-field J candidates and a V continuation with matched trainable backbone."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .edit import Edit
from .tube import Tube

ARMS=('J1','J2','Vmatch','J1plain','J2plain','J1noPath','J2noPath')

def _resize(a, like):
    if a.shape[2:] == like.shape[2:]:
        return a
    return F.interpolate(a, size=like.shape[2:], mode='trilinear', align_corners=False)


def _stage_name(encoder):
    for name in ('stages', 'encoder_stages', 'blocks', 'layers'):
        stages = getattr(encoder,name,None)
        if isinstance(stages,(nn.ModuleList,nn.Sequential)) and len(stages)==5:
            if len({id(m) for m in stages})!=5:
                raise ValueError("V encoder stages must not share module objects")
            return name
    raise ValueError("Unrecognised V.encoder. Identify the five ordered scale stages in "
                     "VesMamba_3d.py and adapt _stage_name. Do not train an unverified prefix.")



class Study(nn.Module):
    def __init__(self,core,arm,checkpointing=True):
        super().__init__()
        if arm not in ARMS: raise ValueError(arm)
        self.arm=arm
        self.core = core.requires_grad_(False).eval()
        self.student = copy.deepcopy(self.core)
        self.checkpointing = bool(checkpointing)
        self.stage_name = _stage_name(self.student.encoder)
        c = tuple(int(v) for v in core.encoder_features_per_stage[:5])
        d = self.decoder
        if len(c)!=5 or any(len(a)!=5 for a in (d.up_projections,d.decoder_blocks,d.mask_heads)) \
                or any(head.out_channels!=2 for head in d.mask_heads):
            raise ValueError("Expected local V five-level binary PA decoder")

        half=d.mask_heads[-2].in_channels-1
        full=d.mask_heads[-1].in_channels-1
        if arm.startswith('J1'):
            self.head=Edit(half,full,c[3],risk=arm!='J1plain')
        elif arm.startswith('J2'):
            self.head=Tube(half,full,contrast=arm!='J2plain')
        else:
            self.head=None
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


    def _stage(self,i,cur,prev,skip):
        d=self.decoder
        up=d.up_projections[i](_resize(cur,skip))
        decoded=d.decoder_blocks[i](torch.cat((skip,up),1))
        guide=d._foreground_gate_from_logits(_resize(prev,decoded))
        logits=d.mask_heads[i](torch.cat((decoded,guide),1))
        if i==4: return logits,decoded
        gated=d._feature_gate(decoded,logits)
        return (gated,logits,decoded) if i==3 else (gated,logits)

    def forward(self,x,return_aux=False):
        if x.ndim!=5 or x.shape[1]!=1 or any(n%16 for n in x.shape[2:]):
            raise ValueError('Expected a single CTPA channel with spatial dimensions divisible by 16')
        teacher=None
        if return_aux and self.arm.startswith('J2'):
            with torch.no_grad():
                t=self.core(x)
                t=t[0] if isinstance(t,(tuple,list)) else t
                teacher=t[:,1:2].float()-t[:,:1].float()
                del t
        enc=self.student.encoder(x)
        if len(enc)!=5: raise ValueError('Expected five V skips')
        skips=self._ck(self.student.bsf,enc)
        bottle=self._ck(self.student.bottleneck,enc[-1])
        cur=self._ck(self.student.msag,bottle,skips)
        prev=self.decoder.bottleneck_mask(cur)
        out=[]
        for i,skip in enumerate(reversed(skips)):
            def process(*args,index=i):
                return self._stage(index,*args)
            res=self._ck(process,cur,prev,skip)
            if i<4:
                cur,prev=res[:2]
                if i==3: half=res[2]
            else:
                prev,full=res
            out.append(prev)
        aux={}
        if self.head is not None:
            b=prev[:,1:2].float()-prev[:,:1].float()
            if self.arm.startswith('J1'):
                delta,aux=self._ck(self.head,half,full,x,b,enc[3])
            else:
                delta,aux=self._ck(self.head,half,full,x,b)
            if delta.shape!=b.shape: raise ValueError('Expected native correction')
            # Preserve the common-mode component and original logits dtype.
            edit=(delta*.5).to(prev.dtype)
            out[-1]=torch.cat((prev[:,:1]-edit,prev[:,1:2]+edit),1)
        logits=out[::-1] if self.deep_supervision else out[-1]
        if return_aux:
            return logits,dict(teacher=teacher,detail=aux,arm=self.arm)
        return logits

    def groups(self):
        groups = []
        new = (self.head,) if self.head is not None else ()
        seen = set()
        for name,modules,lr in (('head',new,2.e-4),
                                ('v_deep',self._deep(),2.e-6),
                                ('v_tail',self._tail(),3.e-6)):
            if not modules: continue
            params = [p for module in modules for p in module.parameters()]
            if not params or any(not p.requires_grad for p in params):
                raise ValueError("Empty or frozen J parameter group: "+name)
            for p in params:
                if id(p) in seen:
                    raise ValueError("V shares parameters between training groups")
                seen.add(id(p))
            groups.append(dict(name=name,params=params,lr=lr,peak_lr=lr))
        if seen!={id(p) for p in self.parameters() if p.requires_grad} or \
                any(p.requires_grad for p in self.core.parameters()):
            raise ValueError("J optimizer does not match the intended freezing policy")
        return groups

    def compact(self):
        # All fixed parameters and evaluation-only buffers come from the verified V90k.
        return {k:v.detach() for k,v in self.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def restore(self, state):
        own = self.compact()
        if set(own)!=set(state) or any(own[k].shape!=state[k].shape for k in own):
            raise ValueError("J trainable checkpoint keys/shapes do not match")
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
