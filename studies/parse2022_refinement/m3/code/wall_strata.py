"""Training-fold evidence for the wall-localization hypothesis."""
import numpy as np
from monitor_m3 import data,predictions,cv,write_csv
from crossfit import fold

def recall(s,fp):
    if not fp.any() or fp.all():
        return None
    order = np.argsort(-s,kind='stable')
    ends = np.r_[0, np.flatnonzero(np.diff(s[order]))+1, len(s)]
    loss = np.r_[0, np.cumsum(~fp[order])][ends]
    keep = np.flatnonzero(loss<=.05*(~fp).sum())[-1]
    return 100*(ends[keep]-loss[keep])/fp.sum()

def main():
    results=[]
    for i in range(64):
        d=data(i,('loc','target','safe','tab'))
        fp=d['target'][:,0]>.5
        keep=d['safe']
        defined=d['target'][:,1]>=0
        zmm=float(d['tab'][0,61])
        methods={'B_probability':1-d['tab'][:,51].astype('f')}
        for mode in ('single','multi','risk'):
            methods[mode]=predictions(i,mode,d['loc'])[:,0]
        groups={'Reliable_axis':keep,'Unreliable_axis':~keep,
                'Reliable_unique_edge':keep&defined,'Reliable_unresolved_edge':keep&~defined}
        groups['Z_le_1mm' if zmm<=1 else 'Z_gt_1mm']=np.ones_like(fp)
        for key,m in groups.items():
            if not m.any():continue
            rec={k:recall(v[m],fp[m]) for k,v in methods.items()}
            results.append(dict(fold=fold[i],stratum=key,candidates=int(m.sum()),FP=int(fp[m].sum()),
                                z_mm=zmm,**rec))
    summary=[]
    for area in dict.fromkeys(r['stratum'] for r in results):
        subset=[r for r in results if r['stratum']==area]
        pair=[r for r in subset if r['multi'] is not None]
        if not pair:continue
        row=dict(stratum=area,n=len(pair),candidates=sum(r['candidates'] for r in subset),
                 FP=sum(r['FP'] for r in subset),min_z_mm=min(r['z_mm'] for r in subset),max_z_mm=max(r['z_mm'] for r in subset))
        for m in methods:row[m]=float(np.mean([r[m] for r in pair]))
        row['multi_better_single']=sum(int(r['multi']>r['single']) for r in pair)
        summary.append(row)
        print(area,row['n'],row['candidates'],row['FP'],*[round(row[m],2) for m in methods],row['multi_better_single'])
    write_csv(cv/'wall_strata.csv',summary)
if __name__=='__main__':main()
