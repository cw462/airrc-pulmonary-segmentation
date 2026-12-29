"""M1: directional path context, wall/extension specialists and a separate delete head."""
import torch
from torch import nn
import torch.nn.functional as F
from .surface import DetailPyramid,interpolate
from .pathway import Pathway


def decide(v,axis,tip,dist,logits,risk,context,owner):
    """Choose exactly one specialist per voxel. Risk heads only learn via their own labels."""
    wall,ext,drop=logits.unbind(-1)
    center,far,anchor,tail=risk.unbind(-1)
    trust=context['trust'][owner].sigmoid().detach()
    false_node=context['far'][owner].sigmoid().detach()
    strand=context['strand'][owner].sigmoid().detach()
    branch=context['break80'][owner].sigmoid().detach()
    core=center.sigmoid().detach()
    outlier=far.sigmoid().detach()
    support=anchor.sigmoid().detach()
    outside=tail.sigmoid().detach()
    extension=(~v)&((tip>=.30)|(dist< -1.6005))
    logit=torch.where(v,drop,torch.where(extension,ext,wall))
    q=logit.sigmoid()
    raw=2.*q-torch.where(v,1.12,.88)
    # On an extension, an unreliable upstream path costs more. On a wall, rely
    # primarily on local evidence. Centerline and path risks apply to deletions.
    add_cost=.24*outlier+.34*outside+.10*false_node+.08*(1.-support)
    add_cost=add_cost+torch.where(extension,.24,.065)*(1.-trust)
    drop_cost=.27*core+.17*branch*(.25+.75*core)+.25*strand+.055*trust
    utility=raw-torch.where(v,drop_cost,add_cost)
    # A false predicted skeleton may be removed only if multiple cues agree.
    exception=(q>.88)&(trust<.20)&(core<.08)&(branch<.12)
    allow=(~axis|exception)&(~extension|(tip>=.30))
    soft_exception=(torch.sigmoid((q-.88)/.035)*torch.sigmoid((.2-trust)/.04)
                    *torch.sigmoid((.08-core)/.02)*torch.sigmoid((.12-branch)/.025))
    gate=torch.where(axis,soft_exception,1.)*(~extension|(tip>=.30)).float()
    soft=gate*torch.sigmoid(utility/.145)
    return dict(raw=raw,utility=utility,allow=allow,extension=extension,logit=logit,
                center=center,far=far,anchor=anchor,tail=tail,
                p=torch.where(v,1.-soft,soft),edit=soft,
                joint_branch=branch,joint_strand=strand)


def specialist(width):
    return nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,1))


class Correction(nn.Module):
    def __init__(self,c4,c2,c1):
        super().__init__()
        self.context=DetailPyramid(c4,c2,c1)
        self.pathway=Pathway()
        self.joint=nn.Linear(48,2)
        self.profile=nn.Sequential(nn.Conv1d(4,12,3,padding=1),nn.SiLU(),
                      nn.Conv1d(12,8,3,padding=1),nn.SiLU(),nn.Flatten())
        self.fuse=nn.Sequential(nn.Linear(8*11+16+4+6+48,96),nn.LayerNorm(96),nn.SiLU(),
                                nn.Linear(96,64),nn.LayerNorm(64),nn.SiLU())
        self.offset=nn.Linear(64,1)
        self.logwidth=nn.Linear(64,1)
        self.risk=nn.Linear(64,4)
        self.wall=specialist(66)
        self.extend=specialist(66)
        self.drop=specialist(66)
        for layer in (self.offset,self.wall[-1],self.extend[-1],self.drop[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode(self,item,device):
        rep=self.pathway({k:item[k] for k in ('x','path','orient')},device)
        rep['strand'],rep['break80']=self.joint(rep['hidden']).unbind(1)
        return rep

    def forward(self,points,axis,fields,d0,tip,owner,context):
        n=len(points)
        if (points.shape!=(n,49) or fields.shape!=(n,8) or
            any(x.shape!=(n,) for x in (axis,d0,tip,owner))):
            raise ValueError('M1 requires aligned sparse fields')
        v=points[:,48]>.5
        rays=points[:,:33].reshape(n,3,11)
        diff=F.pad(rays[:,0:1,1:]-rays[:,0:1,:-1],(0,1))
        hu=self.profile(torch.cat([rays,diff],1))
        gap=fields[:,1]-fields[:,0]
        geo=torch.stack((axis,d0/4.,(gap/6.).clamp(-1,1),tip),1)
        h=self.fuse(torch.cat([hu,points[:,33:],geo,fields[:,2:],context['hidden'][owner]],1))
        mu=d0+4.8*torch.tanh(self.offset(h).flatten()/4.8)
        width=.18+1.02*self.logwidth(h).flatten().sigmoid()
        features=torch.cat([h,(mu/4.)[:,None],width[:,None]],1)
        writes=torch.cat([head(features) for head in (self.wall,self.extend,self.drop)],1)
        prior=-1.25-.32*gap.abs().clamp(max=6.)
        logits=prior[:,None]+8.*torch.tanh(writes/8.)
        out=decide(v,axis>.5,tip,d0,logits,self.risk(h),context,owner)
        return dict(mu=mu,width=width,**out)


def forward_points(net,dense,batch):
    device=dense.device
    with torch.autocast(device.type,enabled=False):
        ten=lambda a:torch.as_tensor(a,device=device)
        field=interpolate(dense,ten(batch['xyz']).float())
        points=ten(batch['points']).float()
        records,contexts=[],[]
        for i,g in enumerate(batch['graphs']):
            ctx=net.branch.encode(g,device)
            contexts.append(ctx)
            # No reference columns in model inputs. FOV/pad is accounted for in the loss.
            row=points[i]
            records.append(net.branch(row[:,:49],row[:,49],field[i],row[:,55],row[:,56],
                                      ten(batch['node'][i]).long(),ctx))
        return {k:torch.stack([d[k] for d in records]) for k in records[0]},contexts


def objective(net,batch,device):
    ten=lambda v:torch.as_tensor(v,device=device)
    dense=net(ten(batch['data']).float())
    out,contexts=forward_points(net,dense,batch)
    with torch.autocast(device.type,enabled=False):
        pts=ten(batch['points']).float()
        valid=ten(batch['valid']).bool()
        weight=ten(batch['weights']).float()*valid
        v=pts[...,48]>.5
        y,axis,far,r,d=pts[...,50:55].unbind(-1)
        target=(v!=(y>.5)).float()
        p=out['p']
        def avg(a,mask=valid):
            w=weight*mask
            z=w.sum(1)
            per=(w*a).sum(1)/z.clamp_min(1.e-6)
            return per.sum()/(z>0).sum().clamp_min(1)
        def bce(z,t):
            return F.binary_cross_entropy_with_logits(z,t,reduction='none')
        dice=1.-(2.*(weight*p*y).sum(1)+1.)/((weight*(p+y)).sum(1)+1.)
        dice=dice.sum()/valid.any(1).sum().clamp_min(1)
        # Correct for the overlapping point strata before estimating event probabilities.
        seg=avg(bce(out['logit'],target))
        mu,width=out['mu'],out['width']
        signed=(2.*y-1.)*d
        wall=.5*avg(F.smooth_l1_loss(mu,signed,beta=.8,reduction='none'))+.5*avg(bce(mu/width,y))
        nodes=[]
        for ctx,g in zip(contexts,batch['graphs']):
            pred=torch.stack([ctx[k] for k in ('trust','far','strand','break80')],1)
            mass=ten(g['mass']).float()
            errors=bce(pred,ten(g['labels']).float())
            nodes.append(.5*errors.mean(0)+.5*(mass[:,None]*errors).sum(0)/mass.sum())
        trust,bad,strand,flip=torch.stack(nodes).mean(0).unbind()
        graph=(trust+bad+avg(bce(out['anchor'],r)))/3.
        # Soft regret in the Dice numerator at the predeclared 0.88 reference.
        benefit=2.*target-torch.where(v,1.12,.88)
        gain=avg(benefit.abs()*(out['edit']-target).abs())
        # Stress targets are train-only. They do not stand in for a measured HD95 or BDR80.
        surface=(avg(bce(out['far'],far))+avg(bce(out['tail'],pts[...,57]),~v)
                 +strand)/3.+.5*avg(p,~v&(pts[...,57]>.5))
        branch=.5*avg(bce(out['center'],axis))+.5*flip+avg(1.-p,axis>.5)
        keep=avg(out['edit'],target==0)
        base=dice+.30*seg+.20*wall+.20*graph
        guard=.15*gain+.15*surface+.10*branch+.05*keep
        with torch.no_grad():
            edit=(out['utility']>0)&out['allow']
            logs=dict(loss_dice=dice,loss_ce=seg,loss_wall=wall,loss_graph=graph,loss_gain=gain,
                      loss_surface=surface,loss_branch=branch,loss_keep=keep,
                      valid_points=valid.sum(),weight_mass=weight.sum(),mean_width=avg(width),
                      hard_add_rate=avg(edit,~v),hard_drop_rate=avg(edit,v),
                      extension_fraction=avg(out['extension'],~v),mean_correct_prob=avg(out['logit'].sigmoid()))
        return base,guard,{k:v.detach() for k,v in logs.items()}
