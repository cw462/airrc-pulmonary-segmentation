"""Decompose val16 edits on each device against its own V replay. No historical files."""
import numpy as np
RADIUS=1.6
count=np.count_nonzero


def near(y,flat,spacing):
    """For changed voxels only. Exists a voxel of the opposite GT class within 1.6 mm."""
    spacing=np.asarray(spacing,float)
    if spacing.shape!=(3,) or not np.all(np.isfinite(spacing)&(spacing>0)):
        raise ValueError('间距无效')
    radius=np.floor((RADIUS+1.e-6)/spacing).astype(int)
    if np.prod(2*radius+1)>50000:
        raise ValueError('检查物理单位')
    offsets=[np.asarray(q)-radius for q in np.ndindex(tuple(2*radius+1))]
    offsets=sorted((q for q in offsets if np.any(q) and np.linalg.norm(q*spacing)<=RADIUS+1e-6),
                   key=lambda q:np.linalg.norm(q*spacing))
    out=np.zeros(len(flat),bool)
    for start in range(0,len(flat),100000):
        s=slice(start,start+100000)
        c=np.array(np.unravel_index(flat[s],y.shape)).T
        t=y.ravel()[flat[s]]
        for q in offsets:
            idx=np.flatnonzero(~out[s])
            if not len(idx): break
            p=c[idx]+q
            valid=np.all((p>=0)&(p<np.asarray(y.shape)),axis=1)
            out[s][idx[valid]]=y[tuple(p[valid].T)]!=t[idx[valid]]
    return out


def transitions(y,v,u,spacing):
    """Decompose patient Dice delta exactly. Only changes on the original grid can contribute."""
    idx=np.flatnonzero(v!=u)
    close=near(y,idx,spacing)
    t=y.ravel()[idx]
    positive=u.ravel()[idx]
    tp0=int(count(v&y))
    den0=int(count(y)+count(v))
    den1=int(count(y)+count(u))
    d0=2.*tp0/den0
    d1=2.*int(count(u&y))/den1
    rows=[]
    for group,take in [('within_1p6mm',close),('beyond_1p6mm',~close)]:
        a=int(count(take & t & positive))
        b=int(count(take & ~t & positive))
        c=int(count(take & ~t & ~positive))
        e=int(count(take & t & ~positive))
        change=100*((2.-d0)*(a-e)-d0*(b-c))/den1
        rows.append(dict(region=group,fix_fn=a,new_fp=b,fix_fp=c,new_fn=e,
                         delta_fp_ml=(b-c)*np.prod(spacing)/1000.,
                         delta_fn_ml=(e-a)*np.prod(spacing)/1000.,dice_contribution_pp=change))
    if abs(sum(r['dice_contribution_pp'] for r in rows)-100*(d1-d0))>1e-8:
        raise ValueError('区域分解未闭合')
    return rows



def attribution(gt,v,u,extension):
    """Measure after the final connectivity step, never choose a policy by these GT values."""
    gt,v,u=(np.asarray(m,bool) for m in (gt,v,u))
    ext=np.asarray(extension)
    if (gt.shape!=v.shape or u.shape!=v.shape or ext.ndim!=1 or ext.dtype.kind not in 'iu'
            or len(ext)!=len(np.unique(ext)) or np.any(ext<0) or np.any(ext>=u.size)):
        raise ValueError('Bad M1 extension audit input')
    edits=np.flatnonzero(v!=u)
    adds=edits[u.ravel()[edits]]
    drops=edits[v.ravel()[edits]]
    if not np.isin(ext,adds).all():raise ValueError('Invalid extension after propagation')
    wall=np.setdiff1d(adds,ext,assume_unique=True)
    tp=int(np.count_nonzero(gt&v))
    base=int(gt.sum()+v.sum())
    d0=2.*tp/base
    den=int(gt.sum()+u.sum())
    out={}
    for mode,points in [('wall',wall),('extension',ext),('delete',drops)]:
        plus=mode!='delete'
        good=int((gt.ravel()[points]==plus).sum())
        bad=len(points)-good
        out[mode+'_right']=good
        out[mode+'_wrong']=bad
        out[mode+'_pp']=100.*((2.-d0)*good-d0*bad if plus else d0*good-(2.-d0)*bad)/den
    a=out['wall_right']+out['extension_right']
    b=out['wall_wrong']+out['extension_wrong']
    c=out['delete_right']
    e=out['delete_wrong']
    def score(a,b,c,e): return 200.*(tp+a-e)/(base+a+b-c-e)
    out.update(measured=score(a,b,c,e),reject_false_adds_GT=score(a,0,c,e),
               restore_true_deletes_GT=score(a,b,c,0),correct_only_GT=score(a,0,c,0))
    if abs(sum(out[k+'_pp'] for k in ('wall','extension','delete'))-(out['measured']-100*d0))>1.e-7:
        raise ValueError('M1 specialist decomposition mismatch')
    return out
