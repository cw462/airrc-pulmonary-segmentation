"""Retrospective upper bound on Dice for the fixed M3-B proposals on 16 development cases."""
import json
import numpy as np
from pathlib import Path
from k4_io import image,paths,name
from crossfit import cache,root,js

def main():
    cases=[]
    for i in range(64,80):
        key=name(i)
        f=paths(i)
        v,geo=image(f['v'])
        y,_=image(f['gt'],geo)
        with np.load(root/'pred'/('M3B_'+key+'.npz')) as a:
            idx=a['idx']
            flip=a['take'] & ~a['removed']
            preds=a['probability']
            accepted=a['accept']
            added=a['added']
        with np.load(cache/'base'/('path_'+key+'.npz')) as a:
            chosen=a['points']
        v=v.copy(order='C')
        v.ravel()[idx[flip]]^=True
        where=idx[chosen]
        assert len(np.unique(where))==len(where) and not v.ravel()[where].any()
        tp=np.count_nonzero(v&y)
        den=np.count_nonzero(v)+np.count_nonzero(y)
        gain=np.count_nonzero(y.ravel()[where])
        base=200.*tp/den
        measured=json.loads((root/'scores'/(key+'.json')).read_text())
        assert abs(base-next(r['dice'] for r in measured if r['method']=='M3-A2'))<1e-7
        p,line,branch,bad=preds.T
        cases.append(dict(patient=key,paths=len(preds),point_count=len(where),possible_tp=gain,
            precision_filter=int(np.sum(p>=.56)),joint_filter=int(np.sum((p>=.56)&(bad<.20))),
            accepted=int(accepted.sum()),n_add=int(added.sum()),base=base,
            optimistic=200.*(tp+gain)/(den+gain)))
    totals={k:sum(r[k] for r in cases) for k in ('paths','point_count','possible_tp','precision_filter','joint_filter','accepted','n_add')}
    totals['n']=len(cases)
    for k in ('base','optimistic'):totals[k]=sum(r[k] for r in cases)/len(cases)
    totals['scope']='16 validation cases. Uses labels to add every correct proposal voxel, ignoring path continuity. Not a model prediction.'
    js(root/'report'/'path_ceiling.json',totals)
    print(totals)
if __name__=='__main__':main()
