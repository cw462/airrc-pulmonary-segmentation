"""Train-only G1 error cache on the unaugmented *working* grid.

All arrays and coordinates are z,y,x. Before converting volumes to arrays,
the caller must check physical alignment (spacing, origin, axes and transforms).
Use a fingerprint covering V90k, preprocessing, training labels and inference
settings. This module also binds the cache to the complete training ID set.

For the hard slot, choose a patient by the original training distribution,
then sample 'fp' or 'fn'. If sample() returns None, draw the baseline crop
for the SAME patient. Apply the same crop/pad and augmentation to image, GT,
centerline, ordered path and validity. Never pass GT-derived errors at inference.
"""
from collections import OrderedDict
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from scipy import ndimage


def _triple(seq):
    if isinstance(seq, (int, np.integer)):
        seq = (seq,) * 3
    seq = tuple(operator.index(i) for i in seq)
    if len(seq) != 3:
        raise ValueError("Expected a z,y,x triple")
    return seq


def crop_start(point, shape, patch, rng, jitter=16):
    """Return the lower corner of a jittered, clipped crop, before augmentation.

    A scalar patch size or a triple is accepted. Negative starts require left
    padding for dimensions shorter than the crop. The returned interval always
    contains the chosen point even for jitter larger than half the patch.
    """
    shape, patch, point = _triple(shape), _triple(patch), _triple(point)
    jitter = operator.index(jitter)
    if jitter < 0 or min(patch) < 1 or min(shape) < 1:
        raise ValueError("Invalid patch, shape or jitter")
    result = []
    for q, n, p in zip(point, shape, patch):
        if not 0 <= q < n:
            raise ValueError("Point outside the working grid")
        lo = max(min(0, n-p), q-p+1)
        hi = min(max(0, n-p), q)
        start = q - p//2 + int(rng.integers(-jitter, jitter+1))
        result.append(min(hi, max(lo, start)))
    return tuple(result)


def _flat_errors(pred, target, valid):
    """Collect errors in bounded slabs to avoid full-volume masks and int64 indices."""
    shape = pred.shape
    area = shape[1] * shape[2]
    depth = max(1, (2**21) // area)
    dtype = np.uint32 if math.prod(shape) <= 2**32 else np.uint64
    chunks = {'fp': [], 'fn': []}
    for start in range(0, shape[0], depth):
        sl = slice(start, start+depth)
        p, t = pred[sl], target[sl]
        if valid is None:
            keep = True
        else:
            v = valid[sl]
            if not np.all((v == 0) | (v == 1)):
                raise ValueError("Validity mask must be binary")
            keep = v == 1
        for arr in (p, t):
            if np.any(keep & (arr != 0) & (arr != 1)):
                raise ValueError("Hard binary masks required; ignore only outside valid")
        for name, cls in (('fp', 1), ('fn', 0)):
            idx = np.flatnonzero(keep & (p == cls) & (t == 1-cls))
            if idx.size:
                chunks[name].append((idx + start*area).astype(dtype))
    return {kind: np.concatenate(parts) if parts else np.empty(0, dtype)
            for kind, parts in chunks.items()}


def _components(flat, shape):
    """Group flat indices by 26-connected component using a cropped label buffer."""
    if flat.size == 0:
        return flat, np.zeros(1, dtype=np.int64)
    if flat.size == math.prod(shape):
        return flat, np.asarray([0, flat.size], dtype=np.int64)
    # For large CTs, label only the bounding box of the errors. No 4D tensor,
    # no full-size sorting, and only one class's label image in memory at a time.
    coords = np.unravel_index(flat, shape)
    local = tuple(axis - axis.min() for axis in coords)
    del coords
    box = tuple(int(axis.max())+1 for axis in local)
    dtype = np.int32 if math.prod(box) < 2**31 else np.int64
    labels = np.zeros(box, dtype=dtype)
    labels[local] = 1
    n = ndimage.label(labels, structure=np.ones((3,3,3), bool), output=labels)
    ids = labels[local]
    del labels, local
    offsets = np.cumsum(np.bincount(ids, minlength=n+1), dtype=np.int64)
    return flat[np.argsort(ids, kind='stable')], offsets


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=True, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


class HardCache:
    """One atomically published compressed NPZ per training case.

    has(case) validates the cache and returns False if absent or corrupt.
    sample(case, kind, rng) requires a built case. Supply a NumPy Generator
    derived from the run seed and optimizer step for deterministic resumption.
    """
    _budget = 64 * 1024**2  # worker-local decompressed bytes

    def __init__(self, root: Path, train_ids: list[str], fingerprint: str):
        ids = list(train_ids)
        if (not ids or any(not isinstance(x, str) or not x.strip() for x in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("Expected unique, non-empty training case IDs")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise ValueError("Supply a nonempty cache fingerprint")
        self.train_ids = frozenset(ids)
        self.tag = _hash(['hard26-v1', fingerprint, sorted(ids)])
        self.directory = Path(root) / self.tag
        self.directory.mkdir(parents=True, exist_ok=True)
        self._recent = OrderedDict()
        self._bytes = 0

    def _path(self, case):
        if case not in self.train_ids:
            raise ValueError("Hard sampling is restricted to the training whitelist")
        return self.directory / (_hash([self.tag, case]) + '.npz')

    def has(self, case):
        self._path(case)  # do not turn a forbidden case into a cache miss
        try:
            self._load(case)
            return True
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
            return False

    def add(self, case, pred, target, valid=None):
        """Cache binary masks on a single 3D grid. Invalid voxels are excluded."""
        dest = self._path(case)
        pred, target = np.asarray(pred), np.asarray(target)
        valid = None if valid is None else np.asarray(valid)
        if pred.ndim != 3 or min(pred.shape) < 1:
            raise ValueError("Expected a non-empty 3D mask")
        for arr in (pred, target, valid):
            if arr is not None and (arr.shape != pred.shape or arr.dtype.kind not in 'biuf'):
                raise ValueError("Expected aligned numeric 3D masks on one working grid")
        data = dict(shape=np.asarray(pred.shape, np.int64), key=np.asarray(dest.stem))
        for name, flat in _flat_errors(pred, target, valid).items():
            data[name], data[name+'_offsets'] = _components(flat, pred.shape)
        tmp = tempfile.NamedTemporaryFile(dir=self.directory, suffix='.partial', delete=False)
        try:
            with tmp:
                np.savez_compressed(tmp, **data)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, dest)
            self._drop(case)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def _drop(self, case):
        if case in self._recent:
            self._bytes -= self._recent.pop(case)[1]

    def _load(self, case):
        path = self._path(case)
        st = path.stat()
        stamp = (st.st_ino, st.st_size, st.st_mtime_ns)
        if case in self._recent:
            if self._recent[case][0] == stamp:
                self._recent.move_to_end(case)
                return self._recent[case][2]
            self._drop(case)
        with np.load(path, allow_pickle=False) as f:
            if f['key'].item() != path.stem:
                raise ValueError("Cache identity mismatch")
            data = {k:f[k] for k in ('shape','fp','fp_offsets','fn','fn_offsets')}
        shape = data['shape']
        if shape.shape != (3,) or shape.dtype.kind not in 'iu' or shape.min() < 1:
            raise ValueError("Corrupt cache shape")
        for kind in ('fp','fn'):
            x, off = data[kind], data[kind+'_offsets']
            if (x.ndim != 1 or off.ndim != 1 or not off.size or x.dtype.kind != 'u'
                    or off.dtype.kind != 'i' or off[0] != 0 or off[-1] != x.size
                    or np.any(np.diff(off) <= 0)
                    or (x.size and int(x.max()) >= math.prod(map(int, shape)))):
                raise ValueError("Corrupt hard-example index")
        size = sum(x.nbytes for x in data.values())
        if size <= self._budget:
            while self._bytes + size > self._budget:
                self._drop(next(iter(self._recent)))
            self._recent[case] = (stamp, size, data)
            self._bytes += size
        return data

    def shape(self, case):
        return tuple(map(int, self._load(case)['shape']))

    def counts(self, case):
        data = self._load(case)
        result = {}
        for k in ('fp','fn'):
            result[k+'_voxels'] = int(data[k].size)
            result[k+'_components'] = int(data[k+'_offsets'].size - 1)
        return result

    def sample(self, case, kind, rng):
        """Sample a uniformly drawn component, then a uniformly drawn voxel."""
        if kind not in ('fp','fn'):
            raise ValueError("kind must be 'fp' or 'fn'")
        d = self._load(case)
        offsets = d[kind+'_offsets']
        if len(offsets) == 1:
            return None
        group = rng.integers(len(offsets)-1)
        idx = rng.integers(offsets[group], offsets[group+1])
        return tuple(map(int, np.unravel_index(int(d[kind][idx]), d['shape'])))
