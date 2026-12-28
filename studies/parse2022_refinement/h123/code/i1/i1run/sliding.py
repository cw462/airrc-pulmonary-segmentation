"""Dual FOV at inference without replacing the local nnU-Net aggregator.

Use one isolated process per validation job. The temporary hooks are confined
to val_v2.predictor_for and the predictor instances returned in this scope.
Verified API shape: nnUNetPredictor 2.6.2 and 2.9.2. No image, label, or
precomputed feature from any other patient is passed to the network.
"""
from contextlib import contextmanager, ExitStack
from functools import wraps
from operator import index
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


def wide_tile(volume, spatial_start, patch_shape):
    """[C,Z,Y,X] -> [C,Pz,Py,Px]. Centered 2x field at twice the spacing.

    Pixel centers of each pooled pair are at 0.5, 2.5, ... in its 2P crop.
    For an even P both grids share the exact center start + (P-1)/2.
    Outside the padded scanner grid the normalized CT is extended with zero.
    At most one 2P tile is padded; never allocate an extra full volume.
    """
    start, size = (tuple(index(i) for i in v) for v in (spatial_start, patch_shape))
    if (volume.ndim != 4 or not volume.is_floating_point() or len(start) != 3 or
            len(size) != 3 or any(p < 2 or p % 2 for p in size)):
        raise ValueError('I1 requires a floating CZYX CT and three even patch dimensions')
    slices, pad = [], []
    for s, p, n in zip(start, size, volume.shape[1:]):
        if s < 0 or s+p > n:
            raise ValueError('Local tile lies outside the padded CT')
        lo = s - p//2
        hi = lo + 2*p
        slices.append(slice(max(lo, 0), min(hi, n)))
        pad[:0] = [max(0, -lo), max(0, hi-n)]
    crop = volume[(slice(None), *slices)].float()
    if any(pad):
        crop = F.pad(crop, pad, mode='constant', value=0.)
    return F.avg_pool3d(crop.unsqueeze(0), kernel_size=2, stride=2)[0]


_HOOK = '_internal_predict_sliding_window_return_logits'


def _tile_info(slicer, shape):
    if len(slicer) != 4 or not all(isinstance(s, slice) for s in slicer):
        raise ValueError('Expected standard nnU-Net 3D CZYX slicers')
    boxes = [s.indices(n) for s,n in zip(slicer,shape)]
    if boxes[0] != (0,1,1) or any(step != 1 or hi <= lo for lo,hi,step in boxes):
        raise ValueError('I1 requires one CT channel and unit-stride 3D tiles')
    return tuple(a for a,_,_ in boxes[1:]), tuple(b-a for a,b,_ in boxes[1:])


class _DualAdapter(nn.Module):
    """Single-image network interface for the original val_v2.validate."""
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.completed_cases = 0
        self._active = None

    @property
    def decoder(self):
        return self.net.decoder

    @property
    def deep_supervision(self):
        return self.net.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self, value):
        self.net.deep_supervision = value

    def wrap(self, predictor):
        if (getattr(predictor,'tile_step_size',None) != .5 or
                getattr(predictor,'use_mirroring',None) is not False or
                getattr(predictor,'network',None) is not self):
            raise ValueError('Require the original uncompiled nnU-Net predictor with I1, '
                             'tile step 0.5, mirroring off. Set nnUNet_compile=false.')
        original = getattr(predictor, _HOOK, None)
        if not callable(original):
            raise TypeError('Cannot bind full CT to tiles: missing nnU-Net method '+_HOOK)

        @wraps(original)
        def case(data, slicers, *args, **kwargs):
            if self._active is not None:
                raise ValueError('Concurrent or nested case calls within a single I1 predictor')
            if (predictor.use_mirroring or predictor.tile_step_size != .5 or
                    predictor.network is not self or not torch.is_tensor(data) or
                    data.ndim != 4 or data.shape[0] != 1 or not data.is_floating_point()):
                raise ValueError('Unexpected I1 predictor or preprocessed CT layout')
            tiles = list(slicers)
            if not tiles:
                raise ValueError('No nnU-Net tiles')
            for sl in tiles:
                _tile_info(sl, data.shape)
            # nnU-Net produces tiles in FIFO order. Association is checked again
            # on the consuming thread. A CPU accumulation retry starts at tile 0.
            self._active = (data, tiles)
            self._cursor = 0
            try:
                output = original(data, tiles, *args, **kwargs)
                if self._cursor != len(tiles):
                    raise ValueError('I1 did not consume one wide crop per nnU-Net tile')
                self.completed_cases += 1
                return output
            finally:
                self._active = None
        return case

    @torch.inference_mode()
    def forward(self, x):
        if self._active is None:
            raise ValueError('Missing full CT. Use dual_validation with the original predictor.')
        data, tiles = self._active
        if self._cursor >= len(tiles) or self.deep_supervision or self.net.training:
            raise ValueError('I1 expects one evaluation forward per tile, no deep supervision')
        sl = tiles[self._cursor]
        start, shape = _tile_info(sl, data.shape)
        if tuple(x.shape) != (1,1,*shape):
            raise ValueError('I1 validation expects one unmirrored 3D tile per call')
        expected = data[sl].unsqueeze(0).to(device=x.device, dtype=x.dtype)
        if not torch.equal(expected, x):
            raise ValueError('Tile order or values changed: refusing a misaligned dual field')
        del expected
        wide = wide_tile(data, start, shape).unsqueeze(0).to(device=x.device, dtype=x.dtype)
        result = self.net(x, wide)
        if not torch.is_tensor(result) or tuple(result.shape) != (1,2,*shape):
            raise ValueError('I1 must return two native-resolution logits in validation')
        self._cursor += 1
        return result


@contextmanager
def dual_validation(v, net):
    """with dual_validation(v, net) as model: v.validate(model, folder, step)

    Do not wrap V90k baseline validation. The original tiling, FP16, Gaussian
    weighting, resampling, argmax and export are all left to the site validator.
    """
    factory = getattr(v, 'predictor_for', None)
    if not callable(factory) or getattr(factory, '_i1_wrapped', False):
        raise TypeError('Use a single dual_validation context with val_v2.predictor_for')
    training, deep = net.training, net.deep_supervision
    adapter = _DualAdapter(net)
    seen = []
    with ExitStack() as stack:
        @wraps(factory)
        def make(*args, **kwargs):
            predictor = factory(*args, **kwargs)
            if not any(predictor is p for p in seen):
                stack.enter_context(patch.object(predictor, _HOOK, adapter.wrap(predictor)))
                seen.append(predictor)
            return predictor
        make._i1_wrapped = True
        try:
            adapter.eval()
            adapter.deep_supervision = False
            stack.enter_context(patch.object(v, 'predictor_for', make))
            yield adapter
            if not adapter.completed_cases:
                raise ValueError('No I1 image processed. Check predictor API and stale outputs.')
        finally:
            net.train(training)
            net.deep_supervision = deep
