"""Post-hoc audit on validation outputs only. No model selection or routing."""
import numpy as np

def coverage(gt,v,p,add,drop):
    count=np.count_nonzero
    for idx,source in [(add,False),(drop,True)]:
        if (idx.ndim!=1 or np.any(idx<0) or np.any(idx>=v.size) or
            np.any(idx[1:]<=idx[:-1]) or np.any(v.ravel()[idx]!=source)):
            raise ValueError('invalid original-grid candidates')
    if (count(p&~v)!=count(p.ravel()[add]) or
        count(v&~p)!=count(~p.ravel()[drop])):
        raise ValueError('mask edited outside the proposed support')
    a=count(gt.ravel()[add])
    c=count(~gt.ravel()[drop])
    tp=count(gt&v)
    fp=count(v)-tp
    fn=count(gt)-tp
    # Optimistic label-assisted voxel gains. Not the gained Dice of a trained system.
    upper=200.*(tp+a)/(count(gt)+count(v)+a-c)
    return dict(proposed_add=len(add),proposed_drop=len(drop),possible_fix_fn=a,possible_fix_fp=c,
                original_fn=fn,original_fp=fp,fn_reachable=a/fn if fn else '',
                fp_reachable=c/fp if fp else '',oracle_voxel_dice_GT_only=upper)
