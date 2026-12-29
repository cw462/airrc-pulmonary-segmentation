"""M1 native-grid train64 data. Read K1 outputs only after commit, or replay V alone."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import json
import os
import tempfile
import time

import numpy as np

from .common import check_split, digest, signature, write

_KINDS = ('ct', 'gt', 'v90k')


def _train(project):
    train, _ = check_split(project.v.SPLIT)
    if list(project.train) != train:
        raise ValueError('Train IDs/order differ from SPLIT')
    return train


def _ready(project):
    path = project.v_cache / 'EXPORT_READY.json'
    if not path.is_file():
        raise FileNotFoundError(f'{path} missing. Wait for K1 or omit --v-cache in a fresh run.')
    info = json.loads(path.read_text(encoding='utf8'))
    train = _train(project)
    if (info.get('teacher_sha256') != project.vsha or
            info.get('split_sha256') != signature(project.v.SPLIT) or
            info.get('n') != len(train)):
        raise ValueError('K1 manifest disagrees with V90k, SPLIT or train64 count')
    files = info.get('files', {})
    want = {f'{kind}/{key}.nii.gz' for key in train for kind in _KINDS}
    if not isinstance(files, dict) or {f for f in files if f.partition('/')[0] in _KINDS} != want:
        raise ValueError('K1 manifest must enumerate exactly train64 for CT, GT and V90k')
    # Never open an arbitrary path provided by a manifest or require other teachers.
    return {name: files[name] for name in sorted(want)}


def _sources(project):
    """Sign only the train files actually used, with no reads from imagesVa or test."""
    train = _train(project)
    if project.v_cache is None:
        paths = {k: (project.raw / 'imagesTr' / f'{k}_0000.nii.gz',
                     project.raw / 'labelsTr' / f'{k}.nii.gz') for k in train}
        hashes = None
    else:
        hashes = _ready(project)
        paths = {k: tuple(project.v_cache / d / f'{k}.nii.gz' for d in _KINDS) for k in train}
    names = []
    for row in paths.values():
        for p in row:
            if not p.is_file():
                raise FileNotFoundError(p)
            s = p.stat()
            names.append((str(p), s.st_size, s.st_mtime_ns))
    return paths, hashes, signature(dict(files=names, hashes=hashes,
                                         v90k=project.vsha, train=train))


def resolve(project, args):
    default = Path(project.v.LABELS).parent
    project.raw = Path(args.raw or default).resolve()
    project.images = Path(args.images or project.raw / 'imagesVa').resolve()
    cache = getattr(args, 'v_cache', None)
    project.v_cache = Path(cache).resolve() if cache else None
    _, _, project.source_id = _sources(project)


def _grid(image):
    n = (image.GetNumberOfComponentsPerPixel() if hasattr(image, 'GetNumberOfComponentsPerPixel')
         else image.GetNumberOfComponents())
    if image.GetDimension() != 3 or n != 1:
        raise ValueError('Expected scalar 3D image')
    grid = (image.GetSize(), image.GetSpacing(), image.GetOrigin(), image.GetDirection())
    if min(grid[0]) < 1 or min(grid[1]) <= 0 or not np.isfinite(np.concatenate(grid)).all():
        raise ValueError('Invalid physical grid')
    return grid


def _header(path):
    import SimpleITK as sitk
    r = sitk.ImageFileReader()
    r.SetFileName(str(path))
    r.ReadImageInformation()
    return _grid(r)


def _aligned(a, b):
    if tuple(a[0]) != tuple(b[0]) or any(
            not np.allclose(x, y, atol=tol, rtol=0)
            for x, y, tol in zip(a[1:], b[1:], (1e-5, 1e-4, 1e-5))):
        raise ValueError('Native size, spacing, origin or direction mismatch')


def _binary(a):
    if not a.any() or any(not ((plane == 0) | (plane == 1)).all() for plane in a):
        raise ValueError('Expected nonempty binary lung artery mask (0/1)')


def read_native(paths):
    """Return native HU (int16/float32), GT, frozen V (bool), spacing in array ZYX order."""
    import SimpleITK as sitk
    ct_path, gt_path, pred_path = paths
    h = sitk.ReadImage(str(ct_path))
    ref = _grid(h)
    raw = sitk.GetArrayViewFromImage(h)
    if raw.dtype.kind not in 'iuf':
        raise ValueError('Invalid CT voxel type')
    ct = np.array(raw, dtype=np.int16 if raw.dtype == np.int16 else np.float32, copy=True)
    del raw, h
    if ct.dtype.kind == 'f' and any(not np.isfinite(plane).all() for plane in ct):
        raise ValueError('CT contains NaN or infinity')
    masks = []
    for p in (gt_path, pred_path):
        h = sitk.ReadImage(str(p))
        _aligned(ref, _grid(h))
        a = sitk.GetArrayViewFromImage(h)
        _binary(a)
        masks.append(a.astype(bool, copy=True))
        del a, h
    return ct, masks[0], masks[1], np.asarray(ref[1][::-1], dtype=np.float64)


@contextmanager
def _frozen_v(project):
    import torch
    v, net = project.v, project.core
    state = (torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled())
    training, deep = net.training, net.decoder.deep_supervision
    try:
        torch.use_deterministic_algorithms(True)
        net.decoder.deep_supervision = False
        with torch.inference_mode():
            p = v.predictor_for('VesMamba', net.eval(), v.PLANS, v.CFG, v.SET)
            if (p.network is not net or p.use_mirroring is not False or p.tile_step_size != .5
                    or p.label_manager.num_segmentation_heads != 2 or net.decoder.deep_supervision):
                raise ValueError('Incompatible V90k predictor, require binary, step .5, no TTA')
            yield p
    finally:
        net.decoder.deep_supervision = deep
        net.train(training)
        torch.use_deterministic_algorithms(state[0], warn_only=state[1])


def _predict(project, pred, key, ct_path, dst):
    import torch
    from nnunetv2.inference.export_prediction import (
        convert_predicted_logits_to_segmentation_with_correct_shape as convert)
    v = project.v
    item = project.dataset.load_case(key)
    if len(item) not in (3, 4):
        raise ValueError('Unsupported nnUNetDataset.load_case')
    x = np.array(item[0], dtype=np.float32, order='C', copy=True)
    # Only geometry from preprocessed properties. No class locations or GT.
    props = {name: item[-1][name] for name in (
        'spacing', 'sitk_stuff', 'bbox_used_for_cropping', 'shape_before_cropping',
        'shape_after_cropping_and_before_resampling')}
    del item
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError('Expected single-channel CZYX CT')
    ref = _header(ct_path)
    shape = tuple(props['shape_before_cropping'][i] for i in v.PLANS.transpose_backward)
    meta = props['sitk_stuff']
    _aligned(ref, (shape[::-1], meta['spacing'], meta['origin'], meta['direction']))
    if not np.allclose(props['spacing'][::-1], ref[1], atol=1e-5, rtol=0):
        raise ValueError('CT and preprocessed spacing differ')
    logits = pred.predict_sliding_window_return_logits(torch.from_numpy(x)).cpu()
    if tuple(logits.shape) != (2, *x.shape[1:]) or any(
            not torch.isfinite(z).all() for z in logits.split(16, dim=1)):
        raise ValueError('Invalid V90k logits')
    del x
    mask = np.asarray(convert(logits, v.PLANS, v.CFG, pred.label_manager, props,
                              return_probabilities=False, num_threads_torch=2))
    del logits
    if mask.shape != shape:
        raise ValueError('V90k output not on native grid')
    _binary(mask)
    with tempfile.TemporaryDirectory(dir=dst.parent) as d:
        tmp = Path(d) / 'mask.nii.gz'
        v.PLANS.image_reader_writer_class().write_seg(mask, str(tmp), props)
        _aligned(ref, _header(tmp))
        os.replace(tmp, dst)


def _generate(project, paths):
    root = project.root / 'v_cache'
    root.mkdir(parents=True, exist_ok=True)
    ledger = root / 'progress.json'
    tag = signature(dict(source=project.source_id, protocol=project.protocol_id,
                         v90k=project.vsha, device=project.device_uuid, version=1))
    native = {k: (*row, root / f'{k}.nii.gz') for k, row in paths.items()}
    with (root / 'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not ledger.exists():
            if any(root.glob('*.nii.gz')):
                raise ValueError('Untracked V masks, choose a fresh output directory')
            write(ledger, dict(identity=tag, files={}, seconds=0.))
        state = json.loads(ledger.read_text(encoding='utf8'))
        if state['identity'] != tag or not set(state['files']).issubset(paths):
            raise ValueError('Incompatible V cache. Use a fresh directory')
        for key, expected in state['files'].items():
            if digest(native[key][-1]) != expected:
                raise ValueError(f'Corrupt V cache for {key}')
        pending = [k for k in paths if k not in state['files']]
        if pending:
            start = time.monotonic()
            with _frozen_v(project) as pred:
                for key in pending:
                    ct, _, dst = native[key]
                    _predict(project, pred, key, ct, dst)
                    state['files'][key] = digest(dst)
                    end = time.monotonic()
                    state['seconds'] += end - start
                    write(ledger, state)
                    start = time.monotonic()
    return native, state['seconds']


def prepare(project):
    """Build or verify predictions for train64 only. No H/J teachers needed."""
    paths, hashes, source = _sources(project)
    if source != project.source_id:
        raise ValueError('Native sources changed after configuration')
    if hashes is not None:
        for name, expected in hashes.items():
            if digest(project.v_cache / name) != expected:
                raise ValueError(f'K1 cache hash mismatch for {name}')
        native, seconds = paths, None  # K1 total also includes other teachers
        mode = 'K1_V90k_only'
    else:
        native, seconds = _generate(project, paths)
        mode = 'independent_V90k'
    if _sources(project)[-1] != source:
        raise ValueError('Native sources changed during preparation')
    write(project.root / 'teacher_cost.json',
          dict(seconds=seconds, provenance=mode, n=len(paths), source_id=source,
               teacher_sha256=project.vsha, split_sha256=signature(project.v.SPLIT),
               cache=project.v_cache or project.root / 'v_cache'))
    project.native = native
