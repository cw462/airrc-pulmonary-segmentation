from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from parse_run.edits import transitions,analyze
from parse_run.common import table

def test():
    with TemporaryDirectory() as t:
        root=Path(t)
        y=np.array([1,0,0,1]).reshape(1,2,2)
        a=np.array([0,0,1,1]).reshape(y.shape)
        b=1-a
        e=transitions(a,b,y,(1,1,2))
        assert e==dict(fix_fp=1,fix_fn=1,new_fp=1,new_fn=1,voxel_ml=.002)
        v={k:np.array([u,u]) for k,u in zip(['dice','bdr80','hd95','fp_ml','fn_ml'],[86.,81.,3.,2.,2.])}
        v['fp_ml']+=np.array([1.,-1.])
        ids=['V01','V02']
        for arm in ('G1','G1D'):
            rr=['V90k'] if arm=='G1' else ['V90k','G1']
            table(root/arm/'edits_10000.csv',[dict(case=i,reference=ref,**e) for i in ids for ref in rr])
        rows,g,md=analyze(root,{arm:{10000:v} for arm in ('G1','G1D')},{'G1':v,'G1D':v},ids)
        assert len(rows)==6 and len(g)==9 and 'G1D vs G1' in md and g[0]['new_fn']==2
    print('edit audit OK')
if __name__=='__main__':
    test()
