"""Single-pass M1. Only CT and predicted V geometry enter the sparse branch."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi
import torch

from lrun import wall
from lrun.common import table
from lrun.native_cache import _header, _aligned


def validation_ct(preprocessed, image, plans):
    """Read the exact cached CT used by val_v2. Discard all non-geometric metadata."""
    import pickle

    preprocessed = Path(preprocessed)
    if Path(image).name != preprocessed.name + '_0000.nii.gz':
        raise ValueError('CT key mismatch')
    with preprocessed.with_suffix('.pkl').open('rb') as stream:
        geom = pickle.load(stream)
    props = {name: geom[name] for name in (
        'spacing', 'sitk_stuff', 'bbox_used_for_cropping', 'shape_before_cropping',
        'shape_after_cropping_and_before_resampling')}
    raw_shape = tuple(props['shape_before_cropping'][i] for i in plans.transpose_backward)
    meta = props['sitk_stuff']
    ref = _header(image)
    _aligned((raw_shape[::-1], meta['spacing'], meta['origin'], meta['direction']), ref)
    if not np.allclose(props['spacing'][::-1], ref[1], atol=1e-5, rtol=0):
        raise ValueError('Preprocessed spacing disagrees with native CT')
    data = np.load(str(preprocessed) + '.npy', mmap_mode='r')
    if data.dtype != np.float16:
        raise ValueError('Expected the frozen PARSE2022 image cache')
    return np.asarray(data, dtype=np.float32), props


def _fields(z, grid):
    """Trilinear interpolation on CPU. Keep exactly one full float32 channel at a time."""
    rows = np.empty((len(grid), 8), dtype=np.float32)
    for i, channel in enumerate(z):
        volume = channel.detach().float().numpy()
        if not np.isfinite(volume).all():
            raise ValueError('Nonfinite M1 slide')
        rows[:, i] = ndi.map_coordinates(volume, grid.T, order=1, mode='nearest', prefilter=False)
        del volume
    return rows


@torch.inference_mode()
def refine(net, z, ct, v, spacing, props, transpose, extract, chunk=32768, trace=None):
    """Build all V fragments once. Filter point proposals to the slide FOV afterwards.

    All hard decisions are relative to the same immutable V, without target inputs.
    Only retained V can seed additions. This propagation occurs across all chunks.
    """
    from lrun.data import native_to_grid
    from lrun import proposals,surface
    if z.ndim!=4 or z.shape[0]!=8 or z.device.type!='cpu' or not z.is_floating_point():
        raise ValueError('Check slide channel count and CPU dtype')
    if v.shape!=ct.shape or v.dtype!=np.bool_ or chunk<1:
        raise ValueError('Expected aligned CT and boolean native V')
    box,a,axis,coords,tips,whole=proposals.build(ct,v,spacing,extract)
    device=next(net.parameters(),torch.empty(0)).device
    context=net.branch.encode(whole,device)
    if not all(torch.isfinite(vv).all() for vv in context.values()):
        raise ValueError('Nonfinite path encoding')
    offset=np.asarray([sl.start for sl in box],np.int32)
    grid=native_to_grid(coords+offset,props,transpose,z.shape[1:])
    valid=((grid>=-.5)&(grid<np.asarray(z.shape[1:])-.5)).all(1)
    coords,tips,nodes=coords[valid],tips[valid],whole['node'][valid]
    if not len(coords):
        raise ValueError('No native candidates in FOV')
    fields=_fields(z,grid[valid])
    del grid,valid,whole
    distances=surface.signed_native(a,coords,spacing).astype(np.float16)
    ext=np.empty(len(coords),dtype=bool)
    positive = np.empty(len(coords), dtype=bool)
    accepted = np.empty(len(coords), dtype=bool)
    stats=[]
    for sl, profiles in wall.features(ct[box], a, coords, spacing, chunk):
        idx = tuple(coords[sl].T)
        points = torch.as_tensor(profiles, device=device, dtype=torch.float32)
        protected = torch.as_tensor(axis[idx], device=device, dtype=torch.float32)
        with torch.autocast(device.type, enabled=False):
            owner=torch.as_tensor(nodes[sl],device=device,dtype=torch.long)
            evidence=torch.as_tensor(fields[sl],device=device,dtype=torch.float32)
            d0=torch.as_tensor(distances[sl],device=device,dtype=torch.float32)
            tip=torch.as_tensor(tips[sl],device=device,dtype=torch.float32)
            out=net.branch(points,protected,evidence,d0,tip,owner,context)
            risk=torch.stack([out[k] for k in ('utility','logit','center','far','anchor','tail','joint_branch','joint_strand')]+[protected,tip,d0,context['trust'][owner].sigmoid(),context['far'][owner].sigmoid()],dim=1)
            stats.append(torch.cat([risk, points[:,:11],evidence],dim=1).cpu().numpy().astype(np.float16))
            ext[sl]=out['extension'].cpu().numpy()
        raw, utility, allow = (out[key] for key in ('raw', 'utility', 'allow'))
        if any(x.shape != (len(profiles),) for x in (raw, utility, allow)) or allow.dtype != torch.bool:
            raise ValueError('Unexpected M1 action shape or veto dtype')
        if not torch.isfinite(raw).all() or not torch.isfinite(utility).all():
            raise ValueError('Nonfinite M1 action')
        positive[sl] = (raw > 0).cpu().numpy()
        accepted[sl] = ((utility > 0) & allow).cpu().numpy()
    all_idx=np.ravel_multi_index((coords+offset).T,v.shape)
    values=np.concatenate(stats,axis=0)
    near=(np.abs(fields[:,1]-fields[:,0]) < .85)&(values[:,0]>-.95)
    trace.update(index=all_idx,values=values,near=all_idx[near])
    del fields

    fg = a[tuple(coords.T)]
    drop, add = accepted & fg, accepted & ~fg
    survivors = a.copy()
    survivors[tuple(coords[drop].T)] = False
    if not survivors.any():
        raise ValueError('M1 removed the entire V anchor')
    # The head owns the axis veto and any high-confidence exception to it.
    final = v.copy(order='C')
    if add.any():
        permitted = survivors.copy()
        permitted[tuple(coords[add].T)] = True
        final[box] = ndi.binary_propagation(
            survivors, structure=np.ones((3, 3, 3), dtype=bool), mask=permitted)
    else:
        final[box] = survivors
    log = dict(n_add=int((~fg).sum()), n_drop=int(fg.sum()),
               positive_add=int((positive & ~fg).sum()), positive_drop=int((positive & fg).sum()),
               accepted_add=int(add.sum()), accepted_drop=int(drop.sum()),
               added=int((final[box] & ~a).sum()), removed=int((~final[box] & a).sum()))
    local=final[box][tuple(coords.T)]
    log.update(proposed_extension=int(ext.sum()),added_extension=int((ext & local & ~fg).sum()),
               added_wall=int((~ext & local & ~fg).sum()),
               removed_predicted_axis=int((drop & axis[tuple(coords.T)]).sum()))
    if trace is not None:
        trace['extension']=np.ravel_multi_index((coords[ext & local & ~fg]+offset).T,v.shape)
    return final, log
