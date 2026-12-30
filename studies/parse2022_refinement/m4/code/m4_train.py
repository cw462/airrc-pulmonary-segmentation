"""Train one patient fold, preserving optimizer, sampling sequence and the exact update count."""
import gc
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from m4_batch import *
from m4_net import Net,objective
from m4_branch import branch_term
from fit_b3 import claim

def fitids(f):
    if f=='0':return list(range(64)),[],list(range(64,80))
    train=sorted(fitted(f))
    cal=train[::6]
    return [i for i in train if i not in cal],cal,held(f)
def key(mode,f):return mode+'_F'+f
def weights(mode,f):return out/'models'/(key(mode,f)+'.pt')
def trained(mode,f):return out/'training'/(key(mode,f)+'.json')
def save_ck(p,state):
    t=p.with_suffix('.part')
    torch.save(state,t)
    t.replace(p)

def train(mode,f,lane):
    ident=key(mode,f)
    fit,cal,test=fitids(f)
    stepmax=5333 if f=='0' else 4000
    if trained(mode,f).exists():return
    torch.manual_seed(2026)
    torch.cuda.reset_peak_memory_stats()
    log('TRAIN',lane,ident,len(fit),'cal',len(cal),'eval',len(test))
    t0=time.monotonic()
    instances=[Case(task(f,i),i,True) for i in fit]
    log('LOADED',ident,'seconds',round(time.monotonic()-t0,2))
    model=Net(mode).to('cuda',memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01,fused=True)
    resume=cache/('resume_'+ident+'.pt')
    start=0
    if resume.exists():
        ck=torch.load(resume,map_location='cpu')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        torch.cuda.set_rng_state(ck['state'])
        start=ck['step']
        log('RESUME',ident,start)
        del ck
    t=time.monotonic()
    init=t
    last=start
    model.train()
    with ThreadPoolExecutor(2) as io:
        waiting=deque()
        def prepare(micro):
            return io.submit(make_batch,instances,2026+micro,2)
        nxt=start*4
        for j in range(4):
            waiting.append(prepare(nxt));nxt+=1
        for step in range(start+1,stepmax+1):
            lr=.000015+.000285*.5*(1+math.cos(math.pi*step/stepmax))
            opt.param_groups[0]['lr']=lr*min(1.,step/(stepmax*.05))
            opt.zero_grad(set_to_none=True)
            total=0.
            for _ in range(4):
                arr=waiting.popleft().result()
                waiting.append(prepare(nxt));nxt+=1
                fine,coarse,batch=inputs(arr)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(fine,coarse)
                loss=objective(logits,batch,mode)/4
                total=total+loss.detach()
                loss.backward()
            if mode=='B' and step>stepmax//2 and step%16==0:
                segment=branch_term(model,instances,step)
                total=total+segment.detach()
                segment.backward()
                if step%400==0 or step-stepmax//2<=16:log('JOINT_BRANCH',ident,step,round(float(segment),6))
            g=torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            if step in (1,10,25,50) or step%100==0 or step==stepmax or step==start+1:
                value=float(total)
                if not math.isfinite(value+float(g)):raise FloatingPointError(ident+' nonfinite')
                now=time.monotonic()
                log('TRAIN_STEP',lane,ident,str(step)+'/'+str(stepmax),'loss',round(value,5),'s/step',round((now-t)/(step-last),4),'elapsed',round(now-init,1),'peakMiB',round(torch.cuda.max_memory_reserved()/2**20))
                last=step;t=now
            if step==200 or step%400==0:
                save_ck(resume,dict(model=model.state_dict(),step=step,opt=opt.state_dict(),state=torch.cuda.get_rng_state()))
    save_ck(weights(mode,f),dict(model=model.cpu().state_dict(),mode=mode,fold=f,step=stepmax,seed=2026))
    js(trained(mode,f),dict(seed=2026,mode=mode,fold=f,fit=fit,cal=cal,test=test,step=stepmax,seconds=time.monotonic()-t0,last_start=start,peak_mib=round(torch.cuda.max_memory_reserved()/2**20)))
    if resume.exists():resume.unlink()
    log('TRAIN_DONE',ident,round(time.monotonic()-t0,1))

def main(lane):
    torch.set_num_threads(1)
    log('READY',lane,torch.cuda.get_device_name())
    jobs=[(m,f) for m in ('B','A','B0') for f in '1234']
    while True:
        remaining=[(m,f) for m,f in jobs if not trained(m,f).exists()]
        if not remaining:break
        for m,f in remaining:
            with claim('m4_train_'+key(m,f)) as ok:
                if not ok or trained(m,f).exists():continue
                train(m,f,lane)
                gc.collect()
                torch.cuda.empty_cache()
                break
        else:time.sleep(6)
    log('CV_FINISHED',lane)
if __name__=='__main__':main(int(sys.argv[1]))
