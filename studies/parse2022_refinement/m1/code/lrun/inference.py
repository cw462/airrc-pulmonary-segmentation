"""Single-pass M1. Only CT and predicted V geometry enter the sparse branch."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi
import torch

from . import wall
from .common import table
from .native_cache import _header, _aligned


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
    from .data import native_to_grid
    from . import proposals,surface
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
            ext[sl]=out['extension'].cpu().numpy()
        raw, utility, allow = (out[key] for key in ('raw', 'utility', 'allow'))
        if any(x.shape != (len(profiles),) for x in (raw, utility, allow)) or allow.dtype != torch.bool:
            raise ValueError('Unexpected M1 action shape or veto dtype')
        if not torch.isfinite(raw).all() or not torch.isfinite(utility).all():
            raise ValueError('Nonfinite M1 action')
        positive[sl] = (raw > 0).cpu().numpy()
        accepted[sl] = ((utility > 0) & allow).cpu().numpy()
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


@torch.inference_mode()
def predict_case(pred, net, image, plans, cfg, extract, preprocessed=None, trace=None):
    """Compute V and M1 with one nnU-Net slide (eight channels) and no TTA."""
    import SimpleITK as sitk
    from .data import projection, _geo
    from nnunetv2.inference.export_prediction import (
        convert_predicted_logits_to_segmentation_with_correct_shape as convert)

    if pred.network is not net or pred.use_mirroring or pred.tile_step_size != .5:
        raise ValueError('Require the original uncompiled, unmirrored half-step predictor')
    if net.training or net.deep_supervision or not Path(image).is_file():
        raise ValueError('M1 inference requires eval mode and a native CT image')
    if preprocessed is None:
        prep = cfg.preprocessor_class(verbose=False)
        x, _, props = prep.run_case([str(image)], None, plans, cfg, pred.dataset_json)
        x = x.astype(np.float16).astype(np.float32)
    else:
        x, props = validation_ct(preprocessed, image, plans)
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError('Expected a single preprocessed CT channel')
    native = sitk.ReadImage(str(image))
    projection(_geo(native), props, plans.transpose_forward, x.shape[1:])
    manager = pred.label_manager
    if manager.num_segmentation_heads != 2 or getattr(manager, 'has_regions', False):
        raise ValueError('Require ordinary 2-class logits')
    channels=8
    try:
        if channels==8:
            pred.label_manager = SimpleNamespace(num_segmentation_heads=8)
        z = pred.predict_sliding_window_return_logits(torch.from_numpy(np.ascontiguousarray(x))).cpu()
    finally:
        pred.label_manager = manager
    if tuple(z.shape) != (channels, *x.shape[1:]):
        raise ValueError('Incorrect slide shape')
    del x
    # Restore the binary label manager before the original V export. The
    # untouched first two channels are never thresholded in preprocessed space.
    mask = np.asarray(convert(z[:2], plans, cfg, manager, props,
                              return_probabilities=False, num_threads_torch=2))
    if any(not ((s == 0) | (s == 1)).all() for s in mask):
        raise ValueError('Expected binary V export')
    v = mask.astype(bool, copy=False)
    del mask
    ct = sitk.GetArrayViewFromImage(native)
    spacing = props['spacing']
    final, log = refine(net, z, ct, v, spacing, props, plans.transpose_forward, extract, trace=trace)
    return v, final, props, log


def validate_native(project, net, dst, step):
    """Audit V after inference. The same inference path runs at every step."""
    from .project import predictor

    v = project.v
    dest = dst / 'masks'
    dest.mkdir(parents=True, exist_ok=False)
    pred = predictor(v, net.eval())
    reader = v.PLANS.image_reader_writer_class()
    logs = []
    for i, key in enumerate(project.val, 1):
        image = project.images / (key + '_0000.nii.gz')
        trace={}
        anchor, result, props, log = predict_case(
            pred, net, image, v.PLANS, v.CFG, project.site.skeleton_coordinates,
            preprocessed=project.source / key,trace=trace)
        # Compare with same-card replay only after both masks have been computed.
        saved, old = reader.read_seg(str(project.root / 'validation_00000' / 'masks' / (key + '.nii.gz')))
        if (saved.shape != (1, *anchor.shape) or not np.array_equal(anchor, saved[0])
                or old['sitk_stuff'] != props['sitk_stuff']):
            raise RuntimeError(f'Anchor mismatch V{i:02d}. Check the V model, slide, precision and export.')
        if step == 0 and not np.array_equal(anchor, result):
            raise AssertionError('Initial M1 inference changed V')
        if step:
            with (dst/f'extension_{i:02d}.npy').open('wb') as f:
                np.save(f,trace['extension'],allow_pickle=False)
        reader.write_seg(result.astype(np.uint8), str(dest / (key + '.nii.gz')), props)
        logs.append(dict(case=f'V{i:02d}', step=step, **log))
        del anchor, result, saved
        print(getattr(net,'arm','M1')+'_NATIVE', step, i, flush=True)
    table(project.root / f'actions_{step:05d}.csv', logs)
