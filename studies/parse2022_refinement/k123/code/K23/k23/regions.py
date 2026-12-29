"""Decompose val16 edits on each device against its own V replay. No historical files."""
import numpy as np
RADIUS=1.6
count=np.count_nonzero


def near(y,flat,spacing):
    """For changed voxels only. Exists a voxel of the opposite GT class within 1.6 mm."""
    spacing=np.asarray(spacing,float)
    if spacing.shape!=(3,) or not np.all(np.isfinite(spacing)&(spacing>0)):
        raise ValueError('间距无效')
    radius=np.floor(RADIUS/spacing+1e-9).astype(int)
    if np.prod(2*radius+1)>50000:
        raise ValueError('检查物理单位')
    offsets=[np.asarray(q)-radius for q in np.ndindex(tuple(2*radius+1))]
    offsets=sorted((q for q in offsets if np.any(q) and np.linalg.norm(q*spacing)<=RADIUS+1e-8),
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


def wall_ceiling(gt,base,spacing,extract):
    """Scoring only. Grant perfect labels to all editable wall voxels, relaxing connectivity."""
    from .profile import geometry
    box,v,axis,coords=geometry(base,spacing,extract)
    idx=tuple(coords.T)
    y=gt[box][idx]
    allowed_fp=int(count(v[idx]&~y))
    allowed_fn=int(count(~v[idx]&y))
    tp=int(count(gt&base))
    n,m=int(count(gt)),int(count(base))
    dice=200.*tp/(n+m)
    upper=200.*(tp+allowed_fn)/(n+m+allowed_fn-allowed_fp)
    return dict(v_dice=dice,oracle_upper_dice=upper,room_pp=upper-dice,
                fixable_fp=allowed_fp,fixable_fn=allowed_fn,locked_fp=m-tp-allowed_fp,
                locked_fn=n-tp-allowed_fn,axis_fp=int(count(axis&~gt[box])))
