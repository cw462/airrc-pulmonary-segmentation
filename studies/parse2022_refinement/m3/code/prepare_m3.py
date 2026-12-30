"""Candidate cohorts with nested B heads. Only the original frozen B is used for the development set."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import time
import numpy as np
import torch
from scipy.special import expit
from crossfit import root,previous,b_path,case,patch_path,held,log
from fit_b3 import order
from fusion import name,paths,image,attach,save_np,block
from train_m2 import Head,normalize,policy
from m3_patches import build

def arm_a(i,d,v):
    x=d['x'].astype('f')
    h,m,k,base=(d[key] for key in ('h','m','k','base'))
    if 'q_pass' in d:
        qpass,exposed=d['q_pass'],d['surface_veto']
    else:
        k0,u=block(i,d['idx'],base)
        if not np.array_equal(k,k0):raise ValueError('K4 decisions differ from existing fold')
        qpass,exposed=u[:,1]>.32,u[:,2]>.20
    risk=x[:,4]*expit(np.maximum(x[:,18],x[:,20]))
    wall=h & ((x[:,10]==0) | qpass | k | m)
    branch_add=m & ~base & (x[:,26]>.55) & (risk<.20) & ((x[:,24]>=.30)|(x[:,9]>-1.0))
    veto=d['critical'] | (~base & (exposed | (risk>.55)))
    return attach(v,d['idx'],(wall|k|branch_add|(m&h))&~veto)

@torch.inference_mode()
def one(arg):
    tag,i=arg
    dest=patch_path(tag,i)
    if dest.exists():return
    start=time.monotonic()
    ck=previous/'models/M2-B_10000.pt' if tag=='0' else b_path(tag)
    state=torch.load(ck,map_location='cpu',weights_only=True)
    assert state['step']==10000 and state.get('held','0')==tag
    net=Head(51)
    net.load_state_dict(state['model'])
    net.eval()
    d=case(tag,i)
    x=torch.as_tensor(d['x'],dtype=torch.float32)
    probs=net(normalize(x,state['mean'],state['std'])).sigmoid().numpy()
    idx=d['idx']
    if i>=64:
        with np.load(previous/'features'/(name(i)+'.npz')) as old: a=old['a']
        with np.load(previous/'pred/10000'/(name(i)+'.npz')) as old:
            assert np.array_equal(idx,old['idx'])
            take=old['take']
    else:
        v,_=image(paths(i)['v'])
        a=arm_a(i,d,v)
        take=attach(v,idx,policy(d,probs))
        del v
    out=build(i,idx,d['base'],take,d['x'],a,probs)
    assert (i<64)==('target' in out)
    if not all(np.isfinite(z).all() for z in out.values()):raise ValueError('Nonfinite input '+name(i))
    save_np(dest,idx=idx,take=take,**out)
    log('PATCH',tag,name(i),'candidates',len(out['loc']),'safe',int(out['safe'].sum()),'seconds',round(time.monotonic()-start,1))

def main():
    torch.set_num_threads(1)
    todo=[(tag,i) for tag in order for i in held(tag)]+[('0',i) for i in range(64,80)]
    todo=[a for a in todo if not patch_path(*a).exists()]
    log('BEGIN_PATCHES',len(todo))
    pending={}
    with ProcessPoolExecutor(max_workers=6) as pool:
        while todo or pending:
            for arg in todo.copy():
                if len(pending)>=6:break
                tag,i=arg
                if tag!='0' and not b_path(tag).exists():continue
                todo.remove(arg)
                pending[pool.submit(one,arg)]=arg
            if pending:
                done,_=wait(pending,timeout=3,return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()
                    pending.pop(f)
            else:time.sleep(3)
    log('PATCHES_DONE')

if __name__=='__main__':main()
