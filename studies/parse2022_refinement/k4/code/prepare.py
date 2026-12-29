"""Prepare native candidate tables as soon as each training prediction is ready."""
import os,sys,time,traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from k4_io import name,root,image,paths,save_np,load_np
from k4_features import extract

def file(i,mode):
    return root/'data'/(mode+'_'+name(i)+'.npz')
def process(i,mode):
    t=time.monotonic()
    dest=file(i,mode)
    src=paths(i)
    m=load_np(root/'maps'/(name(i)+'.npz'))
    v,geo=image(src['v'])
    ct,_=image(src['ct'],geo,True)
    sp=np.array(geo[1][::-1])
    k=v.copy()
    k.ravel()[m['k2']] ^= True
    p=v.copy()
    p.ravel()[m['k3']] ^= True
    hj={} if mode=='core' else {t:image(src[t],geo)[0] for t in ('h','j')}
    c=extract(ct,v,k,p,sp,m['aux_idx'],m['aux'],**hj)
    del k,p,ct,hj,m
    if not np.isfinite(c['x']).all(): raise ValueError('nonfinite features')
    if i<64:
        from k4_risk import targets
        y,_=image(src['gt'],geo)
        c.update(targets(y,v,sp,geo[3],c))
        for key in ('q','surface','branch'):
            a=c[key]
            if not np.isfinite(a).all() or (a<0).any() or (a>1).any():
                raise ValueError('invalid target '+key)
    save_np(dest,**c)
    return (name(i),mode,len(c['size']),c['x'].shape[1],round(time.monotonic()-t,1))

def main():
    todo=[(i,mode) for i in range(80) for mode in (['core','plus'] if i<64 else ['core'])]
    pending={}
    tries={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        while pending or todo:
            for item,f in list(pending.items()):
                if not f.done():continue
                del pending[item]
                try:
                    print(time.strftime('%F %T'),'TABLE',*f.result(),flush=True)
                except Exception:
                    traceback.print_exc()
                    if tries[item]>=2:raise
                    todo.append(item)
            for item in todo.copy():
                if len(pending)>=4:break
                i,mode=item
                if file(i,mode).exists():todo.remove(item);continue
                if not (root/'maps'/(name(i)+'.npz')).is_file():continue
                todo.remove(item)
                tries[item]=tries.get(item,0)+1
                pending[item]=pool.submit(process,i,mode)
            if not pending and todo:time.sleep(4)
            elif pending:time.sleep(1)
    print(time.strftime('%F %T'),'TABLES_COMPLETE')
if __name__=='__main__':main()
