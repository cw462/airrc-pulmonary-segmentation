"""Synthetic native grids and a mock nnUNet predictor, no patient data required."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import torch

from k23.common import digest, signature, write
from k23.native_cache import prepare, read_native, resolve

GEO = dict(spacing=(.7, .8, 1.4), origin=(.5, 0., -2.), direction=(0., -1., 0., 1., 0., 0., 0., 0., 1.))
SHAPE = (3, 4, 5)


def save(a, name, geometry=GEO):
    h = sitk.GetImageFromArray(a)
    h.SetSpacing(geometry['spacing'])
    h.SetOrigin(geometry['origin'])
    h.SetDirection(geometry['direction'])
    sitk.WriteImage(h, str(name))


class Writer:
    @staticmethod
    def write_seg(mask, name, props):
        save(mask, name, props['sitk_stuff'])


class TestNativeCache(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / 'raw'
        ids = [f'sub{i:03}' for i in range(100)]
        split = dict(train=ids[:64], val=ids[64:80], test=ids[80:])
        v = NS(SPLIT=split, LABELS=self.raw / 'labelsTr', PLANS=NS(
            transpose_backward=(0, 1, 2), image_reader_writer_class=Writer), CFG=NS(), SET={})
        self.core = torch.nn.Module()
        self.core.decoder = NS(deep_supervision=True)
        self.project = NS(v=v, train=split['train'], vsha='a' * 64, root=self.root / 'run',
                          core=self.core, protocol_id='mock', device_uuid='cpu')
        self.train = self.project.train
        self.base = self.root / 'CT.nii.gz'
        self.mask = self.root / 'mask.nii.gz'
        self.ct = np.full(SHAPE, -800, dtype=np.int16)
        self.ct[1, 1, 1] = 200
        save(self.ct, self.base)
        save((self.ct > 0).astype(np.uint8), self.mask)
        self.args = NS(raw=None, images=None, v_cache=None)

    def test_hu_grid_and_binary(self):
        ct, y, v, spacing = read_native([self.base, self.mask, self.mask])
        np.testing.assert_array_equal(ct, self.ct)
        self.assertEqual(y.dtype, np.bool_)
        np.testing.assert_array_equal(v, self.ct > 0)
        np.testing.assert_allclose(spacing, GEO['spacing'][::-1])
        broken = self.root / 'broken.nii.gz'
        save(y.astype('uint8'), broken, dict(GEO, origin=(0., 0., 0.)))
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            read_native([self.base, self.mask, broken])
        save(y.astype('uint8') * 2, broken)
        with self.assertRaisesRegex(ValueError, 'binary'):
            read_native([self.base, broken, self.mask])

    def test_k1_ready_hash_split_and_ids(self):
        p = self.project
        folder = self.args.v_cache = self.root / 'export'
        with self.assertRaises(FileNotFoundError):
            resolve(p, self.args)
        files = {}
        for kind in ('ct', 'gt', 'v90k'):
            (folder / kind).mkdir(parents=True)
            for key in self.train:
                name = f'{kind}/{key}.nii.gz'
                os.link(self.base if kind == 'ct' else self.mask, folder / name)
                files[name] = digest(folder / name)
        info = dict(n=64, teacher_sha256=p.vsha, split_sha256=signature(p.v.SPLIT), files=files)
        ready = folder / 'EXPORT_READY.json'
        for bad in (dict(teacher_sha256='other'), dict(split_sha256='bad'), dict(n=63),
                    dict(files=dict(files, **{'gt/sub064.nii.gz': 'bad'}))):
            write(ready, dict(info, **bad))
            with self.assertRaises(ValueError):
                resolve(p, self.args)
        for kind in ('ct', 'gt', 'v90k'):
            write(ready, dict(info, files=dict(files, **{f'{kind}/sub000.nii.gz': 'bad'})))
            resolve(p, self.args)
            with self.assertRaisesRegex(ValueError, 'hash'):
                prepare(p)
        write(ready, info)
        resolve(p, self.args)
        prepare(p)
        self.assertEqual(list(p.native), self.train)
        self.assertEqual(p.images, self.raw / 'imagesVa')
        self.assertIsNone(json.loads((p.root / 'teacher_cost.json').read_text())['seconds'])
        np.testing.assert_array_equal(read_native(p.native[self.train[0]])[0], self.ct)

    def test_replay_resume_and_integrity(self):
        p = self.project
        for sub in ('imagesTr', 'labelsTr'):
            (self.raw / sub).mkdir(parents=True)
        for k in self.train:
            os.link(self.base, self.raw / 'imagesTr' / f'{k}_0000.nii.gz')
            os.link(self.mask, self.raw / 'labelsTr' / f'{k}.nii.gz')
        seen = []

        def load(key):
            self.assertIn(key, self.train)
            seen.append(key)
            if len(seen) == 3:
                raise RuntimeError('simulated interruption')
            props = dict(spacing=GEO['spacing'][::-1], sitk_stuff=GEO,
                         bbox_used_for_cropping=[[0, d] for d in SHAPE],
                         shape_before_cropping=SHAPE, class_locations='must not reach export',
                         shape_after_cropping_and_before_resampling=SHAPE)
            return self.ct[None], object(), None, props

        def predict(x):
            self.assertFalse(p.core.training)
            self.assertFalse(p.core.decoder.deep_supervision)
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            return torch.cat([-x, x])

        def convert(z, plans, cfg, labels, props, return_probabilities, num_threads_torch):
            self.assertNotIn('class_locations', props)
            self.assertFalse(return_probabilities)
            return z.argmax(0).numpy().astype('uint8')

        p.dataset = NS(load_case=load)
        p.v.predictor_for = lambda group, net, *_: NS(network=net, tile_step_size=.5,
            use_mirroring=False, label_manager=NS(num_segmentation_heads=2),
            predict_sliding_window_return_logits=predict)
        resolve(p, self.args)
        old_state = torch.are_deterministic_algorithms_enabled()
        fake = NS(convert_predicted_logits_to_segmentation_with_correct_shape=convert)
        with patch.dict(sys.modules, {'nnunetv2.inference.export_prediction': fake}):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                prepare(p)
            self.assertEqual(torch.are_deterministic_algorithms_enabled(), old_state)
            self.assertTrue(p.core.training and p.core.decoder.deep_supervision)
            prepare(p)
            prepare(p)
        self.assertEqual(seen, self.train[:3] + self.train[2:])
        first = p.native[self.train[0]]
        self.assertGreater(json.loads((p.root / 'teacher_cost.json').read_text())['seconds'], 0)
        np.testing.assert_array_equal(read_native(first)[2], self.ct > 0)
        first[2].write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            prepare(p)


if __name__ == '__main__':
    unittest.main()
