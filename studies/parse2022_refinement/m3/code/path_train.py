"""M3-B path recovery. Fit only with the cross-fitted predictions of the 64 training cases."""
import time,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch,joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from crossfit import previous,root,cache,fold,name,paths,image,log,js,b_path,case
from k4_io import save_np,load_np
from train_m2 import Head,normalize
from prepare_m3 import arm_a
from monitor_m3 import data,predictions,decide,rulefile,finished
from m3_eval import guarded
from m3_paths import build_paths
from m3_rescue_eval import score_paths,report

def path_file(i):return cache/'base'/('path_'+name(i)+'.npz')
def score_file(i):return root/'scores'/('path_'+name(i)+'.json')
def wait_for(f):
    while not f.exists():time.sleep(5)

@torch.inference_mode()
def prepare(i):
    if path_file(i).exists():return
    t0=time.monotonic()
    tag=fold[i] if i<64 else '0'
    cut=json.loads(rulefile.read_text())['cutoff']['risk']
    inputs=data(i,('loc','idx','take','safe','group','segment'))
    loc,idx,take=(inputs[k] for k in ('loc','idx','take'))
    risk=predictions(i,'risk',loc)
    propose=decide('risk',risk,inputs,cut)
    v,_=image(paths(i)['v'])
    b=v.copy(order='C')
    b.ravel()[idx[take]]^=True
    removed=np.zeros_like(take)
    removed[loc]=guarded(b,idx[loc],propose)
    del b
    check=previous/'models/M2-B_10000.pt' if i>=64 else b_path(tag)
    ck=torch.load(check,map_location='cpu',weights_only=True)
    net=Head(51)
    net.load_state_dict(ck['model'])
    net.eval()
    d=case(tag,i)
    assert np.array_equal(d['idx'],idx)
    prob=net(normalize(torch.as_tensor(d['x'],dtype=torch.float32),ck['mean'],ck['std'])).sigmoid().numpy()
    if i>=64:
        with np.load(previous/'features'/(name(i)+'.npz')) as f:a=f['a']
    else:
        a=arm_a(i,d,v)
    del v
    info=build_paths(i,idx,take,d['x'],a,prob,removed)
    assert ((i<64)==('target' in info)) and np.isfinite(info['x']).all()
    save_np(path_file(i),idx=idx,take=take,removed=removed,**info)
    log('CANDIDATES',name(i),len(info['x']),'paths',len(info['points']),'points','seconds',round(time.monotonic()-t0,2))

def fit():
    rows=[load_np(path_file(i)) for i in range(64)]
    assert len(rows)==64
    x=np.concatenate([d['x'] for d in rows])
    target=np.concatenate([d['target'] for d in rows])
    weights=np.concatenate([np.full(len(d['x']),1./max(1,len(d['x']))) for d in rows])
    weights/=weights.mean()
    log('PATH_FIT',len(x),'paths',np.mean(target,0))
    models=[]
    for j in range(4):
        model=HistGradientBoostingRegressor(learning_rate=.055,max_iter=90,max_leaf_nodes=12,
                       min_samples_leaf=24,l2_regularization=2.,early_stopping=False,random_state=2026)
        models.append(model.fit(x,target[:,j],sample_weight=weights))
    target=root/'models'/'path_heads.joblib'
    tmp=target.with_suffix('.part')
    joblib.dump(models,tmp,compress=3)
    tmp.replace(target)
    for i in range(64,80):
        d=load_np(path_file(i))
        pred=(np.column_stack([m.predict(d['x']) for m in models]).clip(0,1)
              if len(d['x']) else np.empty((0,4)))
        p,line,branch,bad=pred.T
        merit=2*p-.88+.16*line+.25*branch-.48*bad
        accept=(merit>.16)&(p>=.56)&(bad<.20)&((line>.12)|(branch>.03)|(p>=.72))
        added=np.zeros_like(d['take'])
        added[d['points'][accept[d['group']]]]=True
        save_np(root/'pred'/('M3B_'+name(i)+'.npz'),idx=d['idx'],take=d['take'],removed=d['removed'],
                added=added,probability=pred,accept=accept)
        log('PATH_PRED',name(i),int(accept.sum()),'/',len(accept),'path_vox',int(added.sum()))

def assess(i):
    if score_file(i).exists():return
    d=load_np(root/'pred'/('M3B_'+name(i)+'.npz'))
    rows=score_paths(i,d['idx'],d['take'],d['removed'],d['added'])
    for r in rows:r['case']=name(i)
    js(score_file(i),rows)
    log('PATH_SCORE',name(i))

def main():
    torch.set_num_threads(1)
    log('WAIT_PROBE')
    wait_for(rulefile)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(prepare,range(64)))
        wait_for(finished('0','risk'))
        list(pool.map(prepare,range(64,80)))
    fit()
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(assess,range(64,80)))
    rows=[r for i in range(64,80) for r in json.loads(score_file(i).read_text())]
    report(rows,root/'report'/'rescue')
    log('RESCUE_DONE')
    wait_for(root/'report'/'A_COMPLETE')
    (root/'report'/'COMPLETE').write_text(time.ctime())

if __name__=='__main__':main()
