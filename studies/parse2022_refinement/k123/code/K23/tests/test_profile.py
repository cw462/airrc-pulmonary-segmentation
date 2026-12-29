"""K2 native wall profiles on a synthetic anisotropic vessel. No patient files or GPU."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import torch
from torch import nn

from k23 import profile as wall

CPU = torch.device('cpu')
SPACING = (2., 1., .8)


def vessel():
    v = np.zeros((28, 34, 40), bool)
    v[10:17, 14:19, 18:23] = True
    ct = np.full(v.shape, -500, np.int16)
    ct[13, 16, 22] = -1000   # High removal risk at the attachment
    ct[13, 16, 23:25] = 500  # Two positive candidates connected via that attachment
    ct[13, 16, 16] = 500     # Positive but disconnected from surviving V
    return ct, v


def axis(mask):
    """Return one point per occupied slice on this toy vessel."""
    points = []
    for z, plane in enumerate(mask):
        if plane.any():
            y, x = np.nonzero(plane)
            points.append((z, int(np.median(y)), int(np.median(x))))
    return np.array(points)


def rim(mask):
    points = axis(mask)
    points[:, 2] = np.nonzero(mask)[2].min()
    return points


def save(arr, path):
    image = sitk.GetImageFromArray(arr.astype(np.uint8) if arr.dtype == bool else arr)
    image.SetSpacing(SPACING[::-1])
    image.SetOrigin((.5, -1., 3.))
    image.SetDirection((0., 1., 0., -1., 0., 0., 0., 0., 1.))
    sitk.WriteImage(image, str(path))


class ToyEdit(nn.Module):
    def forward(self, f):
        center = f[:, wall.N // 2]
        # Positive at +500 HU, negative elsewhere. Veto removal only at -1000 HU.
        return 2. * center, torch.where(center < -1.5, 8., -8.)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ct, self.v = vessel()

    def test_band_profile_chunks_and_axis(self):
        v = self.v
        box, crop, protected, coords = wall.geometry(v, SPACING, rim)
        self.assertTrue(all(part.start > 0 for part in box))  # tests nonzero crop offsets
        self.assertFalse(protected[tuple(coords.T)].any())
        band = np.zeros_like(v)
        band[box][tuple(coords.T)] = True
        self.assertFalse(band[9, 16, 20])  # axial step exceeds 1.6 mm
        self.assertTrue(band[13, 16, 24])  # two in-plane steps of 0.8 mm
        self.assertFalse(band[13, 16, 25])
        self.assertFalse(band[13, 16, 18])  # protected predicted axis
        self.assertTrue(band[13, 15, 18])
        feats = np.concatenate([f for _, f in wall.features(self.ct[box], crop, coords,
                                                           SPACING, chunk=11)])
        whole = next(wall.features(self.ct[box], crop, coords, SPACING))[1]
        np.testing.assert_array_equal(whole, feats)
        self.assertEqual(feats.shape, (len(coords), wall.FEATURES))
        self.assertEqual(feats.dtype, np.float16)
        idx = tuple(coords.T)
        np.testing.assert_array_equal(feats[:, -1], crop[idx])
        np.testing.assert_array_equal(feats[:, wall.N // 2], self.ct[box][idx] / 500.)
        np.testing.assert_array_equal(feats[:, 2 * wall.N + wall.N // 2], crop[idx])
        with self.assertRaises(ValueError):
            wall.geometry(v, (0., 1., 1.), axis)
        with self.assertRaises(ValueError):
            wall.geometry(v, SPACING, lambda _: np.array([[0, 0, 0]]))

    def test_identity_and_anchored_edits(self):
        original = self.v.copy()
        model = wall.Wall().eval()
        x = torch.zeros(2, wall.FEATURES)
        x[1, -1] = 1.
        z, _ = model(x)
        torch.testing.assert_close(z, torch.tensor([-1., 1.]))
        out, info = wall.refine(model, self.ct, self.v, SPACING, rim, CPU)
        np.testing.assert_array_equal(out, original)
        self.assertEqual((info['added'], info['removed']), (0, 0))
        out, info = wall.refine(ToyEdit(), self.ct, self.v, SPACING, rim, CPU)
        np.testing.assert_array_equal(self.v, original)
        self.assertTrue(out[tuple(rim(original).T)].all())
        self.assertTrue(out[13, 16, 22])  # removal veto
        self.assertTrue(out[13, 16, 23:25].all())
        self.assertFalse(out[13, 16, 16])  # rejected detached proposal
        self.assertFalse(out[13, 15, 18])
        self.assertTrue(out[13, 16, 20])  # unchanged interior
        self.assertEqual(info['added'], 2)
        self.assertEqual(info['removed'], np.sum(original & ~out))
        self.assertEqual(info['protected'], len(rim(original)))
        self.assertGreater(info['removed'], 0)

    def test_train_tables_targets_sampling_loss_and_reuse(self):
        gt = np.roll(self.v, 1, axis=2)
        gt[0, 0, 0] = True  # full-case count must include GT beyond V bounding box
        paths = [self.root / f'{d}.nii.gz' for d in ('ct', 'gt', 'v')]
        for data, path in zip((self.ct, gt, self.v), paths):
            save(data, path)
        project = NS(root=self.root, site=NS(skeleton_coordinates=axis),
                     protocol_id='synthetic', source_id='mock', train=['a', 'b'],
                     native={'a': paths, 'b': paths})
        wall.prepare(project)
        with patch('k23.native_cache.read_native', side_effect=AssertionError('must reuse')):
            wall.prepare(project)
        box, _, _, coords = wall.geometry(self.v, SPACING, axis)
        a, stats = project.cache['a']
        self.assertIsInstance(a, np.memmap)
        self.assertFalse(a.flags.writeable)
        self.assertEqual(a.shape, (len(coords), wall.FEATURES + 2))
        self.assertEqual(stats, [(self.v & gt).sum(), self.v.sum(), gt.sum(), len(coords)])
        true_axis = np.zeros_like(gt)
        true_axis[tuple(axis(gt).T)] = True
        np.testing.assert_array_equal(a[:, -2], gt[box][tuple(coords.T)])
        np.testing.assert_array_equal(a[:, -1], true_axis[box][tuple(coords.T)])
        self.assertGreater(a[:, -1].sum(), 0)
        b = wall.batch(project, 42)
        self.assertEqual(set(b['keys']), set(project.train))
        self.assertEqual(b['points'].shape, (2, wall.POINTS, wall.FEATURES + 2))
        self.assertEqual(b['stats'].shape, (2, 4))
        self.assertTrue(torch.equal(b['points'], wall.batch(project, 42)['points']))
        model = wall.Wall()
        primary, aux, details = wall.loss(model, b, CPU)
        self.assertTrue(all(torch.isfinite(value).all() for value in details.values()))
        self.assertGreater(float(details['protect']), 0)
        (primary + aux).backward()
        for head in (model.write, model.risk):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.abs().sum().item(), 0.)
        project.source_id = 'changed'
        with self.assertRaisesRegex(ValueError, 'Stale'):
            wall.prepare(project)
        project.source_id = 'mock'
        with (self.root / 'profiles/T00.npy').open('ab') as f:
            f.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Stale'):
            wall.prepare(project)

    def test_post_native_round_trip_without_gt(self):
        folder = self.root / 'validation'
        (folder / 'masks').mkdir(parents=True)
        p = NS(images=self.root, root=self.root, val=['case'], device=CPU,
               site=NS(skeleton_coordinates=rim))
        path = folder / 'masks' / 'case.nii.gz'
        save(self.ct, p.images / 'case_0000.nii.gz')
        save(self.v, path)
        original = sitk.ReadImage(str(path))
        wall.post_native(p, NS(branch=ToyEdit()), folder, 2000)
        image = sitk.ReadImage(str(path))
        for prop in ('GetSpacing', 'GetOrigin', 'GetDirection', 'GetSize'):
            self.assertEqual(getattr(original, prop)(), getattr(image, prop)())
        expected = wall.refine(ToyEdit(), self.ct, self.v, SPACING, rim, CPU)[0]
        np.testing.assert_array_equal(sitk.GetArrayFromImage(image), expected)
        with (self.root / 'wall_02000.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]['case'], rows[0]['added']), ('V01', '2'))


if __name__ == '__main__':
    unittest.main()
