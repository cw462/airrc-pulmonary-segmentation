"""Retrain the five-output-cadence M2-B head with inner cross-fitted K4 features."""
import sys,time,math,os,fcntl
from contextlib import contextmanager
import numpy as np
import torch
from crossfit import root,case,b_path,tag_plus,fitted,log,overlay_path,js
from train_m2 import Head,seed,steps,sample,objective,normalize,persist,policy

order=['1','12','13','14','2','23','24','3','34','4']

@contextmanager
def claim(key):
    with (root/'locks'/key).open('a') as fd:
        try:fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True

def train(tag):
    torch.manual_seed(seed)
    indices=fitted(tag)
    assert all(tag_plus(tag,i)!=tag for i in indices)
    rows=[case(tag_plus(tag,i),i,True) for i in indices]
    xx=[r['x'] for r in rows]
    sizes=np.array([len(x) for x in xx])
    offsets=sizes.cumsum()-sizes
    mu=np.mean([x.mean(0,dtype=np.float64) for x in xx],0)
    std=np.maximum(np.sqrt(np.mean([((x.astype('f')-mu)**2).mean(0) for x in xx],0)),.03)
    mu[0],std[0]=0.,1.
    def gpu(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32)
    mean,std=gpu(mu),gpu(std)
    x=normalize(gpu(np.concatenate(xx)),mean,std)
    y=gpu(np.concatenate([r['target'] for r in rows]))
    del rows,xx
    sizes=torch.as_tensor(sizes,device='cuda')
    offsets=torch.as_tensor(offsets,device='cuda')
    model=Head(51).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    resume=root/'models'/('resume_B'+tag+'.pt')
    start=0
    if resume.is_file():
        saved=torch.load(resume,map_location='cpu')
        start=saved['step']
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        torch.cuda.set_rng_state(saved['rng'])
    log('B_TRAIN',tag,len(indices),'cases',len(x),'candidates','start',start)
    begin=time.monotonic()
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
        if step%1000==0 or step==1:
            if not torch.isfinite(loss):raise ValueError('nonfinite M2-B loss')
            log('B_STEP',tag,step,round(loss.item(),6),'seconds',round(time.monotonic()-begin,2))
            state=dict(model=model.state_dict(),step=step,seed=seed,mean=mean,std=std,held=tag)
            if step==steps:persist(b_path(tag),state)
            else:persist(resume,dict(**state,optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state()))
    log('B_DONE',tag,'peak_MiB',round(torch.cuda.max_memory_reserved()/2**20))

def run():
    torch.cuda.set_per_process_memory_fraction(.35)
    log('GPU_READY',sys.argv[1],torch.cuda.get_device_name(0))
    while True:
        if all(b_path(t).exists() for t in order):break
        for t in order:
            if b_path(t).exists():continue
            if not all(overlay_path(tag_plus(t,i),i).exists() for i in fitted(t)):continue
            with claim('fitB'+t) as ok:
                if not ok or b_path(t).exists():continue
                train(t)
                torch.cuda.empty_cache()
                break
        else:
            time.sleep(4)
    log('NESTED_B_DONE')

if __name__=='__main__':run()
