"""K3. Per-window competing prototypes from detached V features, no extra teacher."""
import torch
from torch import nn
from torch.nn import functional as F


def up(x,like):
    return F.interpolate(x,size=like.shape[-3:],mode='trilinear',align_corners=False)


def project(cin,cout):
    return nn.Sequential(nn.Conv3d(cin,cout,1,bias=False),nn.GroupNorm(4,cout),nn.SiLU())


def prototypes(embedding,assignment,mass):
    # Normalize within each *individual* patch, never across subjects.
    with torch.autocast(embedding.device.type,enabled=False):
        m=mass.float().flatten(2)
        logits=assignment.float().flatten(2).clamp(-6.,6.)
        weights=m*logits.exp()
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1.e-6)
        vectors=weights@embedding.float().flatten(2).transpose(1,2)
        return F.normalize(vectors,dim=-1,eps=1.e-5)


def evidence(emb,pos,neg):
    with torch.autocast(emb.device.type,enabled=False):
        q=emb.float().flatten(2)
        fg=(pos@q)/.18
        bg=(neg@q)/.18
        size=(len(q),1,*emb.shape[2:])
        return (torch.logsumexp(fg,1)-torch.logsumexp(bg,1)).view(size)


class Competing(nn.Module):
    def __init__(self,quarter,half,full):
        super().__init__()
        self.context=project(quarter,8)
        self.detail=project(half,12)
        self.raw=project(full,8)
        self.encode=nn.Sequential(project(8+12+2,16),
                   nn.Conv3d(16,16,3,padding=1,groups=16,bias=False),project(16,16))
        self.assign=nn.Conv3d(16,8,1)
        self.route=project(16+3,8)
        self.local=nn.Sequential(project(8+8+3,12),nn.Conv3d(12,12,3,padding=1,groups=12),
                                 nn.GroupNorm(4,12),nn.SiLU())
        self.write=nn.Conv3d(12,1,1)
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.write.bias)

    def forward(self,x,base,features):
        f4,f2,f1=features
        b=base[:,1:2].float()-base[:,:1].float()
        p=b.sigmoid()
        # Positive support and look-alike background in the same CT patch.
        # CT is nnU-Net normalized. Use the local contrast distribution, never HU here.
        pmax=F.max_pool3d(p,2,2)
        ct=F.avg_pool3d(x.float(),2,2)
        pos=((pmax-.70)/.30).clamp(0.,1.)
        axes=(2,3,4)
        s=pos.sum(axes,keepdim=True)
        mu=(pos*ct).sum(axes,keepdim=True)/s.clamp_min(1.e-5)
        spread=((pos*(ct-mu).square()).sum(axes,keepdim=True)/s.clamp_min(1.e-5)+.25)
        neg=((.10-pmax)/.10).clamp(0.,1.)*torch.exp(-.5*(ct-mu).square()/spread)
        ok=((s>=4.)&(neg.sum(axes,keepdim=True)>=4.)).float()
        half=self.detail(f2)
        ctx=up(self.context(f4),half)
        h=self.encode(torch.cat([ctx,half,ct.to(half.dtype),pmax.to(half.dtype)],1))
        e=F.normalize(h.float(),dim=1,eps=1.e-5)
        u,w=self.assign(h).chunk(2,1)
        fg=prototypes(e,u,pos)
        bg=prototypes(e,w,neg)
        score=evidence(e,fg,bg)*ok
        routes=self.route(torch.cat([h,(score/5.).to(h.dtype),pos.to(h.dtype),neg.to(h.dtype)],1))
        detail=self.raw(f1)
        local=torch.cat([detail,up(routes,detail),x.to(detail.dtype),p.to(detail.dtype),
                         up(score/5.,detail).to(detail.dtype)],1)
        raw=self.write(self.local(local)).float()
        # Suppress isolated new islands far from any V support. Confidence is unimodal in |b|.
        near=F.max_pool3d((p>=.5).float(),7,1,3)
        gate=ok*near*torch.sigmoid((5.0-b.abs())/1.25)
        d=3.5*torch.tanh(raw/3.5)*gate
        out=base+torch.cat([-d*.5,d*.5],1).to(base.dtype)
        return out,dict(b=b,score=score,near=near,gate=gate,ok=ok,delta=d)


def loss(net,batch,device):
    x=batch['data'].to(device)
    y=batch['target'].float().to(device)
    valid=batch['valid'].to(device).float()
    axis=batch['axis'].to(device).float()*valid
    out,a=net(x,return_aux=True)
    # Apply supervision to the same two rounded logits returned to the sliding-window predictor.
    z=out[:,1:2].float()-out[:,:1].float()
    p=z.sigmoid()
    s=(2,3,4)
    dice=1.-((2.*(p*y*valid).sum(s)+1.)/(((p+y)*valid).sum(s)+1.)).mean()
    def avg(v,w):
        return (v*w).sum()/w.sum().clamp_min(1.)
    support=valid*a['near']*a['ok']
    # BCE in a fixed V-defined region, not biased to train errors only.
    bce=avg(F.binary_cross_entropy_with_logits(z,y,reduction='none'),support)
    target=F.avg_pool3d(y,2,2)
    weight=F.avg_pool3d(valid,2,2).eq(1.).float()*a['ok']
    # Include enhanced competitors anywhere in the crop, and the entire PA neighborhood.
    rim=F.max_pool3d(target,5,1,2)>0
    weight=weight*(.02+.98*rim.float())
    metric=avg(F.binary_cross_entropy_with_logits(a['score'],target,reduction='none'),weight)
    # True centerline margin, cost for pushing GT background above the V decision,
    # and shrinkage of edits on correct, already confident V decisions.
    protect=avg(F.softplus(1.4-z),axis*a['near']*a['ok'])
    far=1.-F.max_pool3d(y,5,1,2)
    fp=avg(F.softplus(z+1.),support*far)
    trusted=(((a['b']>2.)&(y==1))|((a['b']< -2.)&(y==0))).float()
    drift=avg(a['delta'].square(),trusted*support)
    return dice+.40*bce+.12*metric,.035*protect+.10*fp+.012*drift,dict(
        dice_loss=dice.detach(),local_bce=bce.detach(),proto_loss=metric.detach(),
        center=protect.detach(),far_fp=fp.detach(),drift=drift.detach(),
        support_fraction=a['ok'].mean().detach(),mean_abs_update=avg(a['delta'].abs(),support).detach())
