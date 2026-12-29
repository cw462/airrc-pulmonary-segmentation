"""Export the frozen teachers ONCE, for the original training cohort only.

Run in a dedicated GPU process via the K1 launcher. All cache files are private.
One writer holds a directory lock. K1 and Probe can read concurrently only
after EXPORT_READY.json is published. No teacher participates in K1 inference.
"""
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch

from .common import atomic, check_split, digest, signature, write

KINDS = ('ct', 'gt', 'v90k', 'h3_02000', 'j3_02000')
KEYS = ('teacher_sha256', 'h3_sha256', 'j3_sha256', 'n', 'split_sha256', 'files')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _load(path, arm, vsha):
    """Only the published H3/J3 student-only format, never latest.pt."""
    _require(arm in ('H3','J3'), 'Wrong teacher')
    state = torch.load(path, map_location='cpu', weights_only=True)
    _require(isinstance(state, dict) and set(state) ==
             {'arm','step','teacher_sha256','signature','student'},
             'Use the original student_02000.pt compact checkpoint')
    _require(state['arm'] == arm and state['step'] == 2000 and
             state['teacher_sha256'] == vsha,
             'Incorrect teacher, V90k SHA256, or step for '+arm)
    _require(isinstance(state['signature'], str) and len(state['signature'])==64,
             'Teacher signature missing')
    config = path.parent / 'config.json'
    if config.is_file():
        cfg = _read(config)
        _require(cfg['signature']==state['signature'] and cfg['arm']==arm
                 and cfg['teacher_sha256']==vsha and cfg['seed']==2026 and not cfg['demo'],
                 'Teacher config.json does not match the checkpoint or original seed')
    tensors = state['student']
    _require(isinstance(tensors,dict) and tensors and all(
        isinstance(k,str) and torch.is_tensor(v) and torch.isfinite(v).all().item()
        for k,v in tensors.items()), 'Empty/nonfinite teacher state')
    return state


def _restore(core, state, device):
    if state['arm']=='H3':
        from teachers.h3.model import Candidate
        net = Candidate(core, 'H3', checkpointing=False)
    elif state['arm']=='J3':
        from teachers.j3.model import Study
        net = Study(core, 'J3', checkpointing=False)
    else:
        raise ValueError('Unknown teacher')
    expected = net.compact()
    weights = state['student']
    _require(set(expected)==set(weights) and all(
        expected[k].shape==v.shape and expected[k].dtype==v.dtype
        for k,v in weights.items()), 'Teacher state keys, precision or shapes differ')
    net.restore(weights)
    net.deep_supervision = False
    return net.to(device).requires_grad_(False).eval()


def _grid(path, binary=False):
    import SimpleITK as sitk
    if binary:
        im = sitk.ReadImage(str(path))
        data = sitk.GetArrayViewFromImage(im)
        _require(data.ndim == 3 and data.any() and
                 all(np.all((a==0)|(a==1)) for a in data), 'Expected binary non-empty 3D mask')
    else:
        im = sitk.ImageFileReader()
        im.SetFileName(str(path))
        im.ReadImageInformation()
    components = (im.GetNumberOfComponentsPerPixel() if binary else im.GetNumberOfComponents())
    _require(im.GetDimension()==3 and components==1, 'Expected scalar 3D volume')
    return im.GetSize(), im.GetSpacing(), im.GetOrigin(), im.GetDirection()


def _same_grid(x,y):
    _require(len(x)==len(y)==4 and all(
        np.allclose(a,b,atol=1.e-5,rtol=0) for a,b in zip(x,y)), 'Misaligned native grids')


def _predictor(project, net):
    v = project.v
    net.decoder.deep_supervision = False
    p = v.predictor_for('VesMamba', net.eval(), v.PLANS, v.CFG, v.SET)
    _require(p.network is net and p.tile_step_size == .5 and p.use_mirroring is False
             and p.label_manager.num_segmentation_heads==2 and not net.decoder.deep_supervision,
             'Require original uncompiled V predictor, tile step .5, two classes, no TTA')
    return p


@torch.inference_mode()
def _predict(project, predictor, key, grid, output):
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    _require(key in project.train, 'Non-training case')
    item = project.dataset.load_case(key)
    _require(len(item) in (3,4), 'Unexpected local nnUNetDataset.load_case')
    x = np.array(item[0], dtype=np.float32, order='C', copy=True)
    props = {name:item[-1][name] for name in (
        'spacing', 'sitk_stuff', 'bbox_used_for_cropping', 'shape_before_cropping',
        'shape_after_cropping_and_before_resampling')}
    del item  # no label, class locations or case-specific reference features
    _require(x.ndim==4 and x.shape[0]==1 and all(np.isfinite(a).all() for a in x[0]),
             'Expected single-channel finite CT')
    v = project.v
    sitk = props['sitk_stuff']
    raw_shape = tuple(props['shape_before_cropping'][i] for i in v.PLANS.transpose_backward)
    _same_grid((raw_shape[::-1],sitk['spacing'],sitk['origin'],sitk['direction']), grid)
    _require(np.allclose(props['spacing'][::-1],grid[1],atol=1.e-5,rtol=0),
             'Unexpected spacing convention')
    # Direct sliding-window call avoids any reloading of old predictor parameters.
    z = predictor.predict_sliding_window_return_logits(torch.from_numpy(x))
    if torch.is_tensor(z):
        z = z.cpu()
    _require(tuple(z.shape)==(2,*x.shape[1:]) and
             all(np.isfinite(np.asarray(a)).all() for c in z for a in c),
             'Nonfinite or wrong-shaped PA logits')
    del x
    mask = convert_predicted_logits_to_segmentation_with_correct_shape(
        z, v.PLANS, v.CFG, predictor.label_manager, props,
        return_probabilities=False, num_threads_torch=2)
    del z
    _require(tuple(mask.shape)==raw_shape and
             all(np.all((a==0)|(a==1)) for a in mask), 'Invalid native prediction')
    # Use the same writer and geometry metadata as nnU-Net's production exporter.
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        tmp = Path(td)/'mask.nii.gz'
        v.PLANS.image_reader_writer_class().write_seg(mask, str(tmp), props)
        _same_grid(_grid(tmp, binary=True), grid)
        os.replace(tmp,output)


def _raw_paths(raw, key):
    return (raw/'imagesTr'/(key+'_0000.nii.gz'), raw/'labelsTr'/(key+'.nii.gz'))


def _validate_sources(raw, cases):
    meta = []
    for key in cases:
        ct,gt = _raw_paths(raw,key)
        for path in (ct,gt):
            _require(path.is_file(), f'Missing native training source in {path.parent.name}')
            stat=path.stat()
            meta.append((stat.st_size,stat.st_mtime_ns))
    return signature(meta)


def _export_locked(project, cache, h3, j3, raw, cases):
    started = time.monotonic()
    state_path = cache/'.export_state.json'
    ready = cache/'EXPORT_READY.json'
    checkpoints = {'h3_02000':h3,'j3_02000':j3}
    # Reject a wrong step before spending even one V forward.
    for kind,path in checkpoints.items():
        _load(path,kind[:2].upper(),project.vsha)
    tags = dict(n=len(cases), teacher_sha256=project.vsha, h3_sha256=digest(h3),
                j3_sha256=digest(j3), split_sha256=signature(project.v.SPLIT))
    sources = dict(**tags, protocol_id=project.protocol_id, raw=str(raw),
                   raw_meta=_validate_sources(raw,cases), exporter_sha256=digest(__file__),
                   device=str(getattr(project,'device_uuid',project.device)),
                   code={str(p.relative_to(Path(__file__).parents[1])):digest(p)
                         for p in (Path(__file__).parents[1]/'teachers').rglob('*.py')})
    if state_path.exists():
        state = _read(state_path)
        _require(state['sources']==sources, 'Cache inputs changed. Use a new output cache.')
    else:
        _require(not any(cache.iterdir()), 'Not an empty export directory. Never mix caches.')
        state = dict(sources=sources, files={}, seconds=0.)
        write(state_path,state)
    files = state['files']
    expected = {f'{kind}/{key}.nii.gz' for kind in KINDS for key in cases}
    _require(set(files)<=expected, 'Unexpected cache entries')
    for kind in KINDS:
        folder=cache/kind
        _require(not folder.is_symlink(), 'No linked export directories')
        folder.mkdir(exist_ok=True)
        _require(all(p.relative_to(cache).as_posix() in expected and not p.is_symlink()
                     for p in folder.glob('*.nii.gz')), 'Unexpected training cache file')
    for rel, sha in files.items():
        _require(digest(cache/rel)==sha, 'Existing completed cache file changed. Use a new cache.')
    if ready.exists():
        record=_read(ready)
        _require(set(files)==expected and record['files']==files and
                 record['cache_id']==signature(dict(**tags,files=files)) and
                 all(record[k]==a for k,a in tags.items()), 'Stale EXPORT_READY.json')
        return record
    prior_seconds = state['seconds']

    def commit(relative):
        files[relative] = digest(cache/relative)
        state['seconds'] = prior_seconds + time.monotonic() - started
        write(state_path,state)

    grids = {}
    for i,key in enumerate(cases,1):
        for source,kind in zip(_raw_paths(raw,key),KINDS[:2]):
            rel=f'{kind}/{key}.nii.gz'
            path=cache/rel
            if rel not in files:
                with source.open('rb') as src, atomic(path,binary=True) as out:
                    shutil.copyfileobj(src,out,length=2**22)
                commit(rel)
            _require(files[rel]==digest(source), 'Raw source changed during export')
        grid = _grid(cache/'ct'/(key+'.nii.gz'))
        _same_grid(grid,_grid(cache/'gt'/(key+'.nii.gz'), binary=True))
        grids[key]=grid
        print('Export grid', f'T{i:02d}', flush=True)

    for kind in KINDS[2:]:
        if all(f'{kind}/{key}.nii.gz' in files for key in cases):
            continue
        if kind=='v90k':
            net=project.core
        else:
            path=checkpoints[kind]
            _require(digest(path)==tags[kind[:2]+'_sha256'], 'Checkpoint changed')
            net=_restore(project.core,_load(path,kind[:2].upper(),project.vsha),project.device)
        pred = _predictor(project,net)
        for i,key in enumerate(cases,1):
            rel = f'{kind}/{key}.nii.gz'
            if rel in files:
                continue
            _predict(project,pred,key,grids[key],cache/rel)
            commit(rel)
            print('Export',kind,f'T{i:02d}',flush=True)
        del pred,net
        if project.device.type=='cuda':
            torch.cuda.empty_cache()
    _require(set(files)==expected, 'Incomplete train split')
    _require(_validate_sources(raw,cases)==sources['raw_meta'],'Raw data changed')
    _require(digest(h3)==tags['h3_sha256'] and digest(j3)==tags['j3_sha256'],
             'Teacher changed during export')
    manifest = dict(**tags, files=files, seconds=prior_seconds+time.monotonic()-started,
                    origin='frozen_train64', n_predictions=3*len(cases),
                    protocol_id=project.protocol_id)
    manifest['cache_id']=signature({k:manifest[k] for k in KEYS})
    write(ready,manifest)
    return manifest


def export(project, cache, h3, j3, raw):
    """Use only split.train, write a new cache or resume an interrupted K1 export."""
    import fcntl
    cache,h3,j3,raw = [Path(p).resolve() for p in (cache,h3,j3,raw)]
    cases,_ = check_split(project.v.SPLIT)
    _require(cases==list(project.train), 'Loader split disagrees with the original train split')
    _require(cache!=raw and raw not in cache.parents and cache not in raw.parents,
             'Keep the cache separate from the raw dataset')
    _require(not getattr(project,'demo',False), 'No demo teacher cache')
    _require(tuple(project.v.CFG.patch_size)==(128,128,128) and
             np.allclose(project.v.CFG.spacing,(.8,.8,.8)), 'Wrong crop protocol')
    cache.mkdir(parents=True,exist_ok=True)
    fd=os.open(cache,os.O_RDONLY|os.O_DIRECTORY)
    before=torch.are_deterministic_algorithms_enabled()
    warning=torch.is_deterministic_algorithms_warn_only_enabled()
    deep=project.core.decoder.deep_supervision
    training=project.core.training
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.use_deterministic_algorithms(True)
        project.core.eval()
        project.core.decoder.deep_supervision=False
        return _export_locked(project,cache,h3,j3,raw,cases)
    finally:
        os.close(fd)
        project.core.decoder.deep_supervision=deep
        project.core.train(training)
        torch.use_deterministic_algorithms(before,warn_only=warning)
