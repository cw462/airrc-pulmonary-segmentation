"""Read-only train64 cache verification; never binds the reader to the writer's GPU."""
import json
import math
from pathlib import Path
import re

from .common import check_split, digest, signature
from .export import KINDS, KEYS, _require


def _strict_pairs(pairs):
    d={}
    for k,v in pairs:
        _require(k not in d, 'Duplicate cache manifest entry')
        d[k]=v
    return d


def read_json(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return json.load(f,object_pairs_hook=_strict_pairs)


def verify(project, record):
    """Check names before opening any volume. Digests apply to compressed files."""
    train,_=check_split(project.v.SPLIT)
    _require(train==list(project.train),'Training IDs or order differ')
    root=Path(project.teacher_cache)
    _require(root.is_dir(),'Missing train64 cache')
    _require(isinstance(record,dict) and set(KEYS)<=set(record),'Incomplete manifest')
    _require(record['n']==64 and record.get('n_predictions')==192,
             'Incorrect split or teacher prediction count')
    _require(record.get('origin') in ('frozen_train64','trusted_probe_train64'),
             'Unknown cache origin')
    _require(record['teacher_sha256']==project.vsha and
             record['split_sha256']==signature(project.v.SPLIT),
             'V90k or training/validation/holdout split mismatch')
    for k in ('teacher_sha256','h3_sha256','j3_sha256','cache_id'):
        _require(isinstance(record.get(k),str) and re.fullmatch('[0-9a-f]{64}', record[k]),
                 'Invalid digest field '+k)
    _require(len({record[k] for k in ('teacher_sha256','h3_sha256','j3_sha256')})==3,
             'The three teacher checkpoints must be distinct')
    _require(record['cache_id']==signature({k:record[k] for k in KEYS}),
             'Cache identity mismatch')
    elapsed=record.get('seconds')
    _require(elapsed is None or (type(elapsed) in (float,int) and math.isfinite(elapsed)
                                and elapsed>0),'Invalid export timing')
    files=record['files']
    expected={f'{kind}/{key}.nii.gz' for kind in KINDS for key in train}
    _require(isinstance(files,dict) and set(files)==expected and len(files)==320,
             'Expected five files per training ID and no other cases')
    for kind in KINDS:
        folder=root/kind
        _require(folder.is_dir() and not folder.is_symlink(),'Bad cache directory '+kind)
        _require({p.name for p in folder.glob('*.nii.gz')}=={k+'.nii.gz' for k in train},
                 'Missing or unexpected volume in '+kind)
    for rel in sorted(expected):
        p=root/rel
        _require(not p.is_symlink() and p.is_file() and p.stat().st_size>0,
                 'Missing, linked or empty training cache file')
        _require(digest(p)==files[rel],'Training cache digest mismatch for '+p.parent.name)
    return record


def check_ready(project):
    """Consume only completed manifests. Read-only, no global locks or GPU tests."""
    path=Path(project.teacher_cache)/'EXPORT_READY.json'
    _require(path.is_file() and not path.is_symlink(),
             'No verified EXPORT_READY.json. Complete the export or see EXPORT.md.')
    record=read_json(path)
    verify(project,record)
    _require(record==read_json(path),'Cache changed during verification')
    return record
