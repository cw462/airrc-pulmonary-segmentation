"""Register existing Probe train64 masks with an independently trusted manifest.

No hashes are inferred from the prediction files to populate the historical
record. No original cache file is edited. Unverifiable caches need a new export.
"""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from krun.cache import read_json, verify
from krun.common import check_split, digest, signature, write
from krun.export import KEYS, KINDS, _grid, _load, _require, _same_grid


def adopt(cache, manifest, f3, h3, j3, split):
    train,_=check_split(split)
    cache,manifest,f3,h3,j3=[Path(p).resolve() for p in (cache,manifest,f3,h3,j3)]
    _require(cache.is_dir(),'Missing pre-existing cache')
    fd=os.open(cache,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ready=cache/'EXPORT_READY.json'
        _require(not ready.exists() and not ready.is_symlink() and
                 not (cache/'.export_state.json').exists(),
                 'Existing managed or interrupted export. Use its normal runner.')
        historical_sha=digest(manifest)
        r=read_json(manifest)
        _require(isinstance(r,dict) and set(KEYS)<=set(r),
                 'Require the original complete train64 provenance record')
        _require(r['n']==64 and r['split_sha256']==signature(split),
                 'Wrong cohort')
        vsha=read_json(f3)['source_sha256']
        _require(r['teacher_sha256']==vsha and r['h3_sha256']==digest(h3) and
                 r['j3_sha256']==digest(j3),'Trusted teacher hashes do not match')
        _require(r.get('v_step')==90000 and r.get('h3_step')==r.get('j3_step')==2000 and
                 r.get('tile_step_size')==.5 and r.get('use_mirroring') is False,
                 'Missing or incorrect original prediction protocol')
        _load(h3,'H3',vsha)
        _load(j3,'J3',vsha)
        identity={k:r[k] for k in KEYS}
        tag=signature(identity)
        if 'cache_id' in r:
            _require(r['cache_id']==tag,'Inconsistent historical cache identity')
        record=dict(**identity,cache_id=tag,n_predictions=192,origin='trusted_probe_train64',
                    seconds=r.get('seconds'),historical_sha256=historical_sha)
        ctx=SimpleNamespace(v=SimpleNamespace(SPLIT=split),vsha=vsha,train=train,teacher_cache=cache)
        verify(ctx,record)
        for k in train:
            name=k+'.nii.gz'
            grid=_grid(cache/'ct'/name)
            for kind in KINDS[1:]:
                _same_grid(grid,_grid(cache/kind/name,binary=True))
        _require(historical_sha==digest(manifest) and not ready.exists(),
                 'History changed during registration')
        write(ready,record)
        return record
    finally:
        os.close(fd)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('src','cache','manifest','f3','h3','j3'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    src=args.src.resolve()
    sys.path.insert(0,str(src))
    import plan22
    _require(Path(plan22.__file__).resolve()==src/'plan22.py','Wrong split loader')
    try:
        r=adopt(args.cache,args.manifest,args.f3,args.h3,args.j3,plan22.SPLIT)
    except Exception as err:
        raise SystemExit(f'Cannot adopt this cache. For unverified provenance, export into a NEW directory. {err}')
    print('Verified train64 for K1 and Probe',r['cache_id'])
