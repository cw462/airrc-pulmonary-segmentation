"""Patient-balanced training of the M2-B sparse edit and safety heads."""
import time,os,math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from fusion import name,root,save_np,image,paths,attach

seed=2026
steps=10000
features=root/'features'
models=root/'models'

def log(*a):print(time.strftime('%F %T'),*a,flush=True)

class Head(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,96),nn.SiLU(),nn.Dropout(.10),nn.Linear(96,48),
                               nn.SiLU(),nn.Linear(48,4))
    def forward(self,x):
        add,drop,far,center=self.net(x).unbind(1)
        return torch.stack((torch.where(x[:,0]>.5,drop,add),far,center),1)

def normalize(x,mean,std):
    return ((x-mean)/std).clamp(-6.,6.)

def objective(out,y,base):
    prob=out.sigmoid()
    # Decimal 0.88 is the intended Dice level. The edit gain is normalized per sampled patient.
    gain=2*y[:,0]-.88-.24*base
    advantage=gain-.45*y[:,1]-.36*base*y[:,2]+.08*(1.-base)*y[:,2]
    gain_term=-(prob[:,0]*advantage).mean()
    ce=F.binary_cross_entropy_with_logits(out,y,reduction='none').mean(0)
    return ce[0]+.25*ce[1]+.25*ce[2]+.25*gain_term

def bundle(indices,device):
    xx,yy=[],[]
    for i in indices:
        if i>=64:raise ValueError('training cases only')
        with np.load(features/(name(i)+'.npz')) as f:
            xx.append(f['x'])
            yy.append(f['target'])
    sizes=np.array([len(x) for x in xx])
    offsets=sizes.cumsum()-sizes
    mean=np.mean([x.mean(0,dtype=np.float64) for x in xx],0)
    var=np.mean([((x.astype('f')-mean)**2).mean(0) for x in xx],0)
    std=np.maximum(np.sqrt(var),.03)
    mean[0],std[0]=0.,1.
    def asfloat(a):return torch.as_tensor(a,device=device,dtype=torch.float32)
    mean,std=asfloat(mean),asfloat(std)
    x=normalize(asfloat(np.concatenate(xx)),mean,std)
    y=asfloat(np.concatenate(yy))
    return x,y,mean,std,torch.as_tensor(sizes,device=device),torch.as_tensor(offsets,device=device)

def sample(sizes,offsets):
    i=torch.randint(len(sizes),(4,1),device=sizes.device)
    return (offsets[i]+(torch.rand(4,1024,device=sizes.device)*sizes[i]).long()).reshape(-1)

def persist(dest,obj):
    tmp=dest.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(dest)

def train():
    torch.manual_seed(seed)
    dev='cuda'
    x,y,mean,std,sizes,offsets=bundle(range(64),dev)
    model=Head(x.shape[1]).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    resume=models/'resume.pt'
    start=0
    if resume.exists():
        state=torch.load(resume,map_location='cpu')
        start=state['step']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.cuda.set_rng_state(state['rng'])
    log('TRAIN',len(sizes),'patients',x.shape,'start',start,'seed',seed,'GPU',torch.cuda.get_device_name())
    for step in range(start+1,steps+1):
        lr=.00005+.00095*(1+math.cos(math.pi*step/steps))*.5
        opt.param_groups[0]['lr']=lr*min(1.,step/250.)
        ind=sample(sizes,offsets)
        batch=x[ind]
        loss=objective(model(batch),y[ind],batch[:,0])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        if step%500==0 or step==1:
            if not torch.isfinite(loss):raise ValueError('invalid loss')
            log('step',step,'loss',round(loss.item(),6))
            state=dict(model=model.state_dict(),step=step,seed=seed,mean=mean,std=std)
            if step%2000==0:persist(models/('M2-B_%05d.pt'%step),state)
            persist(resume,dict(**state,optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state()))
    log('TRAIN_DONE')

def policy(data,o):
    q,far,center=o.T
    base=data['base']
    risk=data['risk'].astype('f')
    surf=data['surface'].astype('f')
    branch=data['branch'].astype('f')
    plus=2*q-.88-.42*far-.13*risk-.28*surf+.08*center
    minus=2*q-1.12-.36*center-.40*branch-.24*surf
    return np.where(base,(minus>0)&~data['critical'],(plus>0)&(far<.38)&(risk<.68))

@torch.inference_mode()
def infer():
    heads=[]
    for step in range(2000,steps+1,2000):
        ck=torch.load(models/('M2-B_%05d.pt'%step),map_location='cpu',weights_only=True)
        model=Head(len(ck['mean']))
        model.load_state_dict(ck['model'])
        out=root/'pred'/('%05d'%step)
        out.mkdir(parents=True,exist_ok=True)
        heads.append((out,model.eval(),ck['mean'],ck['std']))
    for i in range(64,80):
        fn=name(i)+'.npz'
        if all((o/fn).exists() for o,_,_,_ in heads):continue
        with np.load(features/fn) as f:data=dict(f)
        assert 'target' not in data
        v,_=image(paths(i)['v'])
        x=torch.as_tensor(data['x'],dtype=torch.float32)
        for out,model,mean,std in heads:
            p=model(normalize(x,mean,std)).sigmoid().numpy()
            if not np.isfinite(p).all():raise ValueError('invalid prediction')
            take=attach(v,data['idx'],policy(data,p))
            save_np(out/fn,idx=data['idx'],take=take)
        log('PREDICTED',name(i),'all 5 checkpoints')

if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':
        torch.cuda.set_per_process_memory_fraction(.35)
        train()
    elif sys.argv[1]=='infer':
        torch.set_num_threads(2)
        infer()
