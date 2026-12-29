"""Cache integrity tests, using only temporary synthetic files."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from adopt_cache import adopt
from krun.cache import check_ready
from krun.common import digest, signature, write
from krun.export import KINDS, KEYS

try:
    import SimpleITK as sitk
except ImportError:
    sitk=None


class TestCache(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.folder=self.base/'share'
        self.path=self.folder/'EXPORT_READY.json'
        self.split=dict(train=[f'T{i:02d}' for i in range(64)],
                        val=[f'V{i}' for i in range(16)],test=[f'X{i}' for i in range(20)])
        self.ctx=SimpleNamespace(v=SimpleNamespace(SPLIT=self.split),train=list(self.split['train']),
            vsha='1'*64,teacher_cache=self.folder,device_uuid='GPU-Y')
        self.r=dict(n=64,n_predictions=192,teacher_sha256=self.ctx.vsha,
            h3_sha256='2'*64,j3_sha256='3'*64,split_sha256=signature(self.split),
            origin='frozen_train64',device_uuid='GPU-X',seconds=99.,files={})
        for kind in KINDS:
            (self.folder/kind).mkdir(parents=True)
            for key in self.ctx.train:
                rel=kind+'/'+key+'.nii.gz'
                p=self.folder/rel
                p.write_bytes((kind+key).encode())
                self.r['files'][rel]=digest(p)
        self.save()

    def save(self):
        self.r['cache_id']=signature({k:self.r[k] for k in KEYS})
        write(self.path,self.r)

    def test_other_device_and_corruption(self):
        self.assertEqual(check_ready(self.ctx),self.r)
        (self.folder/'v90k'/'T00.nii.gz').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'digest mismatch'):check_ready(self.ctx)

    def test_wrong_split_and_teacher(self):
        self.r['split_sha256']='2'*64
        self.save()
        with self.assertRaises(ValueError):check_ready(self.ctx)
        self.r['split_sha256']=signature(self.split)
        self.r['teacher_sha256']='9'*64
        self.save()
        with self.assertRaises(ValueError):check_ready(self.ctx)

    def test_holdout_and_wrong_identity(self):
        self.r['cache_id']='9'*64
        write(self.path,self.r)
        with self.assertRaisesRegex(ValueError,'identity'):check_ready(self.ctx)
        self.r['files']['v90k/X1.nii.gz']='3'*64
        self.save()
        with self.assertRaisesRegex(ValueError,'training ID'):check_ready(self.ctx)

    @unittest.skipIf(sitk is None,'Install SimpleITK for NIfTI registration')
    def test_adopt(self):
        self.path.unlink()
        original=self.base/'historic.json'
        f3=self.base/'f3.json'
        write(f3,{'source_sha256':self.ctx.vsha})
        h,j=self.base/'h.pt',self.base/'j.pt'
        for arm,p in [('H3',h),('J3',j)]:
            torch.save(dict(arm=arm,step=2000,teacher_sha256=self.ctx.vsha,signature='5'*64,
                            student={'x':torch.ones(1)}),p)
            self.r[arm.lower()+'_sha256']=digest(p)
        sample=self.base/'image.nii.gz'
        sitk.WriteImage(sitk.Image([2,3,4],sitk.sitkUInt8)+1,str(sample))
        b=sample.read_bytes()
        for name in self.r['files']:
            (self.folder/name).write_bytes(b)
            self.r['files'][name]=digest(sample)
        self.r.pop('cache_id')
        write(original,self.r)
        with self.assertRaisesRegex(ValueError,'protocol'):
            adopt(self.folder,original,f3,h,j,self.split)
        self.assertFalse(self.path.exists())
        self.r.update(v_step=90000,h3_step=2000,j3_step=2000,tile_step_size=.5,use_mirroring=False)
        write(original,self.r)
        out=adopt(self.folder,original,f3,h,j,self.split)
        self.assertEqual(check_ready(self.ctx),out)
        self.assertEqual(out['origin'],'trusted_probe_train64')
        with self.assertRaisesRegex(ValueError,'managed'):
            adopt(self.folder,original,f3,h,j,self.split)


if __name__=='__main__':unittest.main()
