"""Two GPU workers. Outer fold i is never used to fit the corresponding stages."""
import os, time, sys, json
import torch
import numpy as np
from k4_io import save_np,name
from crossfit import root,fold,log,js,patch_path,tag_plus,fitted,held
from fit_b3 import claim
import m3_model

modes=('tab','single','multi','risk')
names=dict(tab='Tab51',single='Single',multi='M3-A1',risk='M3-A2')
def pred_path(f,mode,i):
    return root/'pred'/('F'+f+'_'+mode+'_'+name(i)+'.npz')
def model_path(f,mode):
    return root/'models'/('F'+f+'_'+mode+'.pt')
def finished(f,mode):
    return root/'training'/('F'+f+'_'+mode+'.json')
def inputs(f):
    train=([patch_path(tag_plus(f,i),i) for i in fitted(f)] if f!='0' else
           [patch_path(fold[i],i) for i in range(64)])
    ids=held(f) if f!='0' else list(range(64,80))
    return train,ids,[patch_path(f,i) for i in ids]

def job(f,mode,lane):
    t=time.monotonic()
    train,ids,tests=inputs(f)
    if not all(p.exists() for p in train+tests):return False
    if len(train)!=(48 if f!='0' else 64) or len(tests)!=16:raise ValueError('cohort size')
    model=model_path(f,mode)
    steps=2000 if f!='0' else 2667
    log('HEAD_BEGIN',lane,f,mode)
    torch.cuda.reset_peak_memory_stats()
    m3_model.train(train,mode,steps,model)
    torch.cuda.empty_cache()
    predictions=m3_model.predict(model,tests)
    assert len(predictions)==len(ids)
    for i,z,p in zip(ids,predictions,tests):
        with np.load(p) as inp:
            loc=inp['loc']
            assert z.shape==(len(loc),3)
        save_np(pred_path(f,mode,i),p=z,loc=loc)
    result=dict(fold=f,mode=mode,steps=steps,seed=2026,lane=lane,fit=[p.name for p in train],score=[p.name for p in tests],
                seconds=round(time.monotonic()-t,2),peak_mib=round(torch.cuda.max_memory_reserved()/2**20))
    js(finished(f,mode),result)
    torch.cuda.empty_cache()
    log('HEAD_DONE',lane,f,mode,result['seconds'],result['peak_mib'])
    return True

def main(lane):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for M3')
    torch.cuda.set_per_process_memory_fraction(.36)
    log('WORKER_READY',lane,torch.cuda.get_device_name())
    order=('multi','single','risk','tab') if lane==0 else ('single','multi','tab','risk')
    queue=[(f,m) for f in '1234' for m in order]
    while True:
        remaining=[(f,m) for f,m in queue if not finished(f,m).is_file()]
        if not remaining:break
        for f,mode in remaining:
            with claim('head_'+f+mode) as ok:
                if ok and not finished(f,mode).exists() and job(f,mode,lane):break
        else:time.sleep(4)
    log('PROBE_TRAINED',lane)
    # Calibration uses the training pool only. Validation labels are never read here.
    lock=root/'report/probe/policy.json'
    while not lock.exists():time.sleep(4)
    for mode in ('risk','multi') if lane==0 else ('multi','risk'):
        with claim('final_'+mode) as ok:
            if not ok or finished('0',mode).exists():continue
            if not job('0',mode,lane):raise RuntimeError('missing formal inputs')
    log('LANE_DONE',lane)
if __name__=='__main__':main(int(sys.argv[1]))
