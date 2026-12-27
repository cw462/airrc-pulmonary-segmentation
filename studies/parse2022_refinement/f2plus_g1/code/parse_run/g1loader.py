"""G1 loader for the original PARSE data_v2 and its 3D nnU-Net pipeline.

Import after adding the project's training directory (data_v2.py and plan22)
to sys.path. The caller sets multiprocessing start method 'spawn' under the
main guard, starts a fresh ordered MultiThreadedAugmenter every 500 updates,
and calls loader._finish() in a finally block. Worker and block IDs are zero
based. For retries of one AMP update reuse the same already drawn batch.

hard_code = 1 (FP), 2 (FN), or the corresponding negative code on same-case
baseline fallback. hard_point is in the unaugmented preprocessed z,y,x grid.
It is diagnostic only. It is never an input or a post-augmentation target.
"""
import operator

import numpy as np

import data_v2 as d2
from .hard import crop_start


BLOCK = 500


def _spatial(value):
    value = tuple(operator.index(v) for v in value)
    if len(value) != 3 or min(value) < 1:
        raise ValueError("Expected three positive spatial dimensions in z,y,x")
    return value


class G1Patches(d2.TrainPatches):
    """Retain inherited path injection, padding and nearest-neighbor transforms."""

    def configure_hard(self, cache, block, workers, initial, final):
        self._hard_cache = cache
        self._block = block
        self._workers = workers
        self._initial = np.asarray(_spatial(initial), dtype=np.int64)
        self._final = np.asarray(_spatial(final), dtype=np.int64)
        if np.any(self._initial < self._final):
            raise ValueError("The initial augmentation crop must contain the final patch")
        self._left = (self._initial-self._final)//2
        self._worker = None
        self._local = 0
        self.seed = 2026 + 100*block

    def set_thread_id(self, thread_id):
        tid = operator.index(thread_id)
        if not 0 <= tid < self._workers:
            raise ValueError("Worker outside the configured range")
        self._worker, self._local = tid, 0
        super().set_thread_id(tid)

    def get_indices(self):
        selected = super().get_indices()
        if self._selected is not None or len(selected) != 2:
            raise RuntimeError("Expected one batch of two IDs from the existing nnU-Net loader")
        self._selected = tuple(selected)
        if any(k not in self._hard_cache.train_ids for k in self._selected):
            raise ValueError("Hard sampling requires the original training split")
        return selected

    def get_bbox(self, *args, **kwargs):
        # Always execute the parent draw, including for the slot we may replace.
        # This preserves the original NumPy augmentation stream and gives a
        # same-patient fallback without reselecting an ID or drawing a new crop.
        slot = len(self.origins)
        if self._selected is None or slot >= 2:
            raise RuntimeError("Unexpected nnU-Net case/bbox order")
        shape = args[0] if args else kwargs.get("data_shape", kwargs.get("shape"))
        if shape is None:
            raise RuntimeError("Cannot determine preprocessed z,y,x dimensions")
        shape = _spatial(shape)
        case = self._selected[slot]
        lo, hi = super().get_bbox(*args, **kwargs)
        if len(self.origins) != slot + 1:
            raise RuntimeError("TrainPatches must record one origin per bbox")
        if not np.array_equal(np.asarray(hi)-np.asarray(lo), self._initial):
            raise RuntimeError("Expected the full initial augmentation crop, not the final patch")
        if slot != self._slot:
            return lo, hi
        if shape != tuple(self._hard_cache.shape(case)):
            raise ValueError("G1 cache and nnU-Net image have different working grids")
        # Independent of worker scheduling and the global augmentation RNG.
        rng = np.random.default_rng([2026, 71293, self._index])
        kind = "fp" if self._code == 1 else "fn"
        point = self._hard_cache.sample(case, kind, rng)
        if point is None:
            self._code = -self._code
            return lo, hi
        self._point = tuple(int(v) for v in point)
        final_lo = np.asarray(crop_start(point, shape, self._final, rng, jitter=16))
        # Shift by the augmentation margin; data_v2 still extracts the entire
        # initial patch and handles both negative origins and right padding.
        start = final_lo - self._left
        rel = np.asarray(point)-start
        if not np.all((rel >= self._left) & (rel < self._left+self._final)):
            raise RuntimeError("Error voxel outside the pre-augmentation center patch")
        self.origins[-1] = start.copy()  # used by TrainPatches to translate skeleton IDs
        return start.tolist(), (start+self._initial).tolist()

    def generate_train_batch(self):
        if self._worker is None:
            raise RuntimeError("The ordered augmenter must assign a worker ID first")
        self._index = self._block*BLOCK + self._worker + self._local*self._workers
        self._code = 1 + self._index%2
        # FP0, FN0, FP1, FN1: each error class sees both nnU-Net sampling slots.
        self._slot = (self._index//2)%2
        self._point = (-1, -1, -1)
        self._selected = None
        sample = super().generate_train_batch()
        if self._selected != tuple(sample["keys"]) or len(self.origins) != 2:
            raise RuntimeError("Original nnU-Net keys or origin order changed")
        if tuple(sample["seg"].shape[-3:]) != tuple(self._initial):
            raise RuntimeError("Expected ordered masks on the full initial crop")
        sample.update(hard_index=int(self._index), hard_slot=int(self._slot),
                      hard_code=int(self._code), hard_point=self._point)
        self._local += 1
        return sample


def make_g1_loader(tr, block, cache, workers=3):
    """Return the site's ordered augmenter with only the G1 crop policy changed."""
    block, workers = operator.index(block), operator.index(workers)
    if block < 0 or workers < 1 or tr.batch_size != 2:
        raise ValueError("G1 requires batch 2, nonnegative block and at least one worker")
    train = list(d2.SPLIT["train"])
    if len(train) != len(set(train)) or frozenset(train) != cache.train_ids:
        raise ValueError("Cache training set does not match the original data_v2 split")
    if cache.train_ids.intersection(d2.SPLIT.get("val", [])) or cache.train_ids.intersection(d2.SPLIT.get("test", [])):
        raise ValueError("Overlapping training and held-out IDs")
    cfg = tr.configuration_manager
    rot, dummy, initial, mirror = tr.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
    aug = d2.nnUNetTrainer.get_training_transforms(
        cfg.patch_size, rot, tr._get_deep_supervision_scales(), mirror, dummy,
        order_resampling_data=3, order_resampling_seg=0,
        use_mask_for_norm=cfg.use_mask_for_norm, is_cascaded=tr.is_cascaded,
        foreground_labels=tr.label_manager.foreground_labels,
        regions=None, ignore_label=tr.label_manager.ignore_label)
    names = [type(t).__name__ for t in aug.transforms]
    expected = d2.read(d2.ROOT / "runs/VesMamba/training_augmentation_snapshot.json")
    if names != [t["class"].split(".")[-1] for t in expected["parameters"]["transforms"]]:
        raise RuntimeError("Training transform chain diverged from the original V snapshot")
    aug.transforms.insert(names.index("RemoveLabelTransform"), d2.RecoverPaths(cfg.spacing))
    source = d2.nnUNetDataset(str(d2.DATA / cfg.data_identifier), train)
    dl = G1Patches(source, tr.batch_size, initial, cfg.patch_size, tr.label_manager,
                   oversample_foreground_percent=tr.oversample_foreground_percent,
                   sampling_probabilities=None, pad_sides=None)
    dl.configure_hard(cache, block, workers, initial, cfg.patch_size)
    return d2.MultiThreadedAugmenter(
        dl, aug, workers, num_cached_per_queue=2,
        seeds=[dl.seed+j for j in range(workers)], pin_memory=False, wait_time=.01)
