"""K1 data checks on tiny synthetic volumes only. No project files needed."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch

from krun import data as kd


def original_sample(x,y,info,rng,is_fg,side):
    """Vmatch reference using independent padded indexing."""
    shape=np.asarray(x.shape)
    lo=-np.maximum(0,(side-shape)//2)
    hi=np.maximum(lo,shape-side)
    if is_fg:
        point=info['fg'][int(rng.integers(len(info['fg'])))]
        start=np.clip(point-side//2,lo,hi)
    else:
        start=rng.integers(lo,hi+1)
    flip=tuple(np.flatnonzero(rng.random(3)<.5))
    gain=float(rng.uniform(.9,1.1))
    def take(a,pad):
        box=tuple(slice(s+side,s+2*side) for s in start)
        return np.flip(np.pad(a,side,constant_values=pad)[box],flip).copy()
    xx=take(x,0).astype(np.float32)
    xx*=gain
    return xx,take(y,-1),take


def split():
    return dict(train=[f'tr{i}' for i in range(64)],val=[f'va{i}' for i in range(16)],
                test=[f'te{i}' for i in range(20)])


class TestK1Data(unittest.TestCase):
    def test_crop_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=np.random.default_rng(201)
            shape=(19,9,33)
            x=r.standard_normal(shape).astype(np.float32)
            y=(x>1).astype(np.int8)
            y[:,4,3:6]=-1
            bits=r.integers(0,32,size=shape,dtype=np.uint8)
            path=Path(tmp)/'x.npy'
            np.save(path,bits)
            info=dict(fg=kd.foreground(y==1),shape=shape,dice=.874,path=path)
            for i in range(18):
                init=[2026,811,i]
                rng1=np.random.default_rng(init)
                rng2=np.random.default_rng(init)
                for fg in [False,True]:
                    image,gt,t=kd.sample(x,y,info,rng1,fg,side=16)
                    a,b,take=original_sample(x,y,info,rng2,fg,16)
                    np.testing.assert_array_equal(image.numpy(),a)
                    np.testing.assert_array_equal(gt.numpy(),b==1)
                    np.testing.assert_array_equal(t['valid'].numpy(),b>=0)
                    self.assertAlmostEqual(t['dice'].item(),.874,places=6)
                    for name,bit in kd.BITS.items():
                        self.assertEqual(t[name].dtype,torch.bool)
                        np.testing.assert_array_equal(t[name].numpy(),(take(bits,0)&bit!=0)&(b>=0))
                self.assertEqual(rng1.random(),rng2.random())

    def test_transform(self):
        arr=np.arange(8*9*10).reshape((8,9,10))
        geom=((10,9,8),(0.,0.,0.),np.eye(3).ravel(),(.8,.4,1.6))
        props=dict(shape_before_cropping=(9,10,8),bbox_used_for_cropping=((1,7),(2,9),(1,5)),
                   shape_after_cropping_and_before_resampling=(6,7,4),spacing=(1.6,.4,.8))
        proj=kd.projection(geom,props,(1,2,0),(3,7,8))
        result=kd.project_native(arr,proj)
        z,y,x=np.indices((3,7,8))
        np.testing.assert_array_equal(result,arr[1+x//2,2+2*z,2+y])
        with self.assertRaises(ValueError):
            kd.projection(geom,props,(0,1,2),(3,7,8))
        with self.assertRaises(ValueError):
            kd.projection(geom,props,(1,2,0),(3,7,9))
        with self.assertRaises(ValueError):
            kd.projection(geom,{},(1,2,0),(3,7,8))
        with self.assertRaises(ValueError):
            kd.projection(geom,dict(props,sitk_stuff={'origin':(0,0,1)}),(1,2,0),(3,7,8))

    def test_far(self):
        from scipy.ndimage import distance_transform_edt
        gt=np.zeros((9,12,10),bool)
        gt[1,2,0]=gt[2,3,2]=gt[6,2,4]=True
        np.testing.assert_array_equal(kd._far(gt),distance_transform_edt(~gt) > 2.)

    def test_train_only(self):
        sp=split()
        project=SimpleNamespace(train=sp['train'],v=SimpleNamespace(SPLIT=sp),teacher_cache='.')
        for k in ('va0','te0','../tr0','outside'):
            with self.assertRaises(ValueError):
                kd._train_paths(project,k)
        project.train=sp['train'][:-1]+['va1']
        with self.assertRaises(ValueError):
            kd._train_paths(project,'va1')
        sp['train'][0]=sp['test'][0]
        with self.assertRaises(ValueError):
            kd._train_paths(project,'te0')

    def test_cache_and_batch(self):
        try:
            import SimpleITK as sitk
        except ImportError:
            self.skipTest('SimpleITK needed for the native-grid integration check')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shape=(11,12,13)
            sp=split()
            project=SimpleNamespace(train=sp['train'],v=SimpleNamespace(SPLIT=sp,
                        PLANS=SimpleNamespace(transpose_forward=[0,1,2])),teacher_cache=root,
                        site=SimpleNamespace(skeleton_coordinates=np.argwhere),
                        cache_id='a',fingerprint='b')
            gt=np.zeros(shape,np.uint8)
            gt[4:8,3:8,2:9]=1
            v=gt.copy()
            v[1,2,3]=1
            v[4,3,2]=0
            h=v.copy()
            h[1,2,3]=0
            paths=kd._train_paths(project,'tr0')
            def put(path,a):
                path.parent.mkdir(exist_ok=True)
                image=sitk.GetImageFromArray(a)
                image.SetSpacing(kd.SPACING)
                sitk.WriteImage(image,str(path))
            for key,arr in zip(kd.NAMES,[gt.astype(np.float32),gt,v,h,gt]):
                put(paths[key],arr)
            props=dict(spacing=kd.SPACING,shape_before_cropping=shape,
                       bbox_used_for_cropping=[(0,j) for j in shape],
                       shape_after_cropping_and_before_resampling=shape)
            project.dataset=SimpleNamespace(load_case=lambda case:(gt[None].astype(float),gt[None],None,props))
            item,new=kd._prepare_case(project,'tr0',root)
            self.assertTrue(new)
            self.assertEqual(item['alignment'],1.)
            self.assertEqual(item['counts']['add'],1)
            self.assertEqual(item['counts']['drop'],1)
            self.assertEqual(item['counts']['center'],int(gt.sum()))
            self.assertAlmostEqual(item['dice'],1-1/gt.sum())
            _,new=kd._prepare_case(project,'tr0',root)
            self.assertFalse(new)
            project.cache={k:item for k in project.train}
            pack=kd.batch(project,3)
            self.assertEqual(pack['target'].shape,(2,1,128,128,128))
            self.assertEqual(pack['targets']['dice'].shape,(2,))
            for field in (*kd.BITS,'valid'):
                self.assertEqual(pack['targets'][field].shape,pack['target'].shape)
                self.assertEqual(pack['targets'][field].dtype,torch.bool)
            self.assertTrue(torch.equal(pack['target'].bool(),pack['targets']['center']))
            item['path'].write_bytes(b'bad')
            with self.assertRaises(ValueError):
                kd._prepare_case(project,'tr0',root)
            put(paths['gt'],np.roll(gt,4,0))
            with self.assertRaisesRegex(ValueError,'Preprocessed vs native foreground'):
                kd._prepare_case(project,'tr0',root)


if __name__=='__main__':
    unittest.main()
