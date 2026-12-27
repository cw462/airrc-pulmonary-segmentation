"""Synthetic G1 cache tests. Run python test_hard.py in this directory."""
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
from scipy import ndimage
from parse_run.hard import HardCache, crop_start


class HardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = HardCache(self.root, ['a','b'], 'seed1')
        self.rng = np.random.default_rng(2026)

    def test_domains(self):
        c = self.cache
        p = np.zeros((11,12,13), np.uint8)
        y = p.copy()
        p[0,0,0] = p[1,1,1] = 1  # diagonal adjacency
        p[5:8,5:8,5:8] = 1
        y[10,11,12] = 1
        y[4,3,1] = 255
        valid = y != 255
        for args in [(p,y), (p[None],y[None]), (p,y[1:]), (p,y,valid[1:]),
                     (p*.8,y,valid), (p,y,valid*2)]:
            with self.assertRaises(ValueError):
                c.add('a',*args)
        c.add('a', p,y,valid)
        self.assertEqual(c.shape('a'), p.shape)
        self.assertEqual(c.counts('a'), dict(fp_voxels=29,fp_components=2,fn_voxels=1,fn_components=1))
        self.assertEqual(c.sample('a','fn',self.rng), (10,11,12))
        draws = [c.sample('a','fp',self.rng) for _ in range(4000)]
        self.assertTrue(all(p[pt] == 1 for pt in draws))
        self.assertTrue(.45 < sum(pt[0] < 2 for pt in draws)/len(draws) < .55)
        self.assertTrue(.21 < draws.count((0,0,0))/len(draws) < .29)
        with self.assertRaises(ValueError):
            c.sample('a','FN',self.rng)
        c.add('b',p,p)
        self.assertIsNone(c.sample('b','fp',self.rng))
        self.assertIsNone(c.sample('b','fn',self.rng))
        c.add('b',p*0+1,p*0)
        self.assertEqual(c.counts('b')['fp_components'], 1)
        self.assertEqual(c.counts('b')['fp_voxels'], p.size)

    def test_resumption(self):
        c = self.cache
        p = self.rng.integers(0,2,size=(8,9,10))
        for test in [lambda: c.has('val'),lambda: c.add('val',p,p),
                     lambda: c.sample('test','fn',self.rng)]:
            with self.assertRaises(ValueError):
                test()
        self.assertFalse(c.has('a'))
        c.add('a',p,1-p)
        d = HardCache(self.root,['b','a'],'seed1')
        self.assertTrue(d.has('a'))
        self.assertFalse(HardCache(self.root,['a'],'seed1').has('a'))
        self.assertFalse(HardCache(self.root,['a','b'],'seed2').has('a'))
        for r in range(10):
            self.assertEqual(c.sample('a','fp',np.random.default_rng(r)),
                             d.sample('a','fp',np.random.default_rng(r)))
        shutil.copy2(c._path('a'),c._path('b'))
        self.assertFalse(c.has('b'))
        c._path('a').write_bytes(b'truncated')
        self.assertFalse(c.has('a'))
        d.add('a',p,p)
        self.assertTrue(c.has('a'))
        self.assertEqual(c.counts('a')['fp_components'],0)
        self.assertFalse(list(c.directory.glob('*.partial')))

    def test_random(self):
        for _ in range(12):
            shape = tuple(self.rng.integers(5,21,size=3))
            v,p,y = [self.rng.random(shape) < q for q in (.9,.05,.08)]
            self.cache.add('b',p,y,v)
            d = self.cache.counts('b')
            for k, mask in [('fp',p & ~y & v),('fn',~p & y & v)]:
                _,number = ndimage.label(mask,structure=np.ones((3,3,3),bool))
                self.assertEqual(d[k+'_components'],number)
                self.assertEqual(d[k+'_voxels'],mask.sum())
                pt=self.cache.sample('b',k,self.rng)
                self.assertTrue((not number and pt is None) or mask[pt])

    def test_crop(self):
        rng = self.rng
        for _ in range(500):
            n = rng.integers(1,250,size=3)
            p = rng.integers(1,160,size=3)
            pt = rng.integers(n)
            start=np.asarray(crop_start(pt,n,p,rng,300))
            self.assertTrue(np.all((start<=pt)&(pt<start+p)))
            self.assertTrue(np.all((start>=np.minimum(0,n-p))&(start<=np.maximum(0,n-p))))
        self.assertEqual(crop_start((0,0,0),(64,64,64),128,rng,0),(-64,-64,-64))
        with self.assertRaises(ValueError):
            crop_start((0,0,4),(4,4,4),2,rng)


if __name__ == '__main__':
    unittest.main(verbosity=2)
