"""CPU-only stub of the legacy loader API; no original paths or CTs needed."""
import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from parse_run.hard import HardCache


FINAL = np.array((8,8,8))
INITIAL = np.array((14,13,12))
MARGIN = (INITIAL-FINAL)//2
SHAPES = {"one": (18,16,22), "two": (4,5,3)}


class TrainStub:
    def __init__(self,source,batch,initial,final,labels,**kwargs):
        self.ids = tuple(source)
        self.initial = np.asarray(initial)
        assert batch == 2 and np.array_equal(final,FINAL)
        assert kwargs["oversample_foreground_percent"] == .33

    def set_thread_id(self,tid):
        self.tid = tid

    def get_indices(self):
        return self.ids

    def get_bbox(self,data_shape,force_fg,class_locations):
        lo = np.full(3,-2)
        self.origins.append(lo.copy())
        return lo.tolist(),(lo+self.initial).tolist()

    def generate_train_batch(self):
        self.origins = []
        keys = self.get_indices()
        seg = np.full((2,2,*self.initial),-1,np.float32)
        for i,k in enumerate(keys):
            shape = np.asarray(SHAPES[k])
            if i:
                lo,hi = self.get_bbox(data_shape=shape,force_fg=True,class_locations={})
            else:
                lo,hi = self.get_bbox(shape, False, {})
            assert np.array_equal(lo,self.origins[i])
            assert np.array_equal(np.subtract(hi,lo),self.initial)
            # Reproduce the alignment dependency between the loader bbox
            # and the independently translated TrainPatches path origin.
            point = shape-1
            pt = point-np.asarray(lo)
            if ((pt >= 0) & (pt < self.initial)).all():
                seg[(i,0,*pt)] = 1
                seg[(i,1,*(point-self.origins[i]))] = 42
        return dict(seg=seg, keys=keys, origins=np.stack(self.origins))


class Spatial:
    def __call__(self,b):
        sl = tuple(slice(l,l+n) for l,n in zip(MARGIN,FINAL))
        b["seg"] = b["seg"][(slice(None),slice(None),*sl)]
        return b


class RecoverPaths:
    def __init__(self,spacing):
        self.spacing=spacing

    def __call__(self,**b):
        assert np.array_equal(b["seg"][:,0] == 1, b["seg"][:,1] == 42)
        b["ordered"] = [np.argwhere(m==42) for m in b["seg"][:,1]]
        b["seg"] = b["seg"][:,:1]
        return b


class RemoveLabelTransform:
    def __call__(self,b):
        assert "ordered" in b and b["seg"].shape[1]==1
        return b


class OrderedWorkerStub:
    def __init__(self,dl,aug,workers,seeds,**kwargs):
        self.aug=aug
        self.workers=[copy.deepcopy(dl) for _ in range(workers)]
        self.seeds=seeds
        self.n=0
        for i,w in enumerate(self.workers):
            w.set_thread_id(i)
    def __next__(self):
        w=self.workers[self.n%len(self.workers)]
        b=w.generate_train_batch()
        self.n+=1
        for transform in self.aug.transforms:
            b = transform(**b) if isinstance(transform,RecoverPaths) else transform(b)
        return b


def _augment(*args,**kwargs):
    assert kwargs["order_resampling_seg"]==0
    return NS(transforms=[Spatial(),RemoveLabelTransform()])


def _load():
    d=ModuleType("data_v2")
    d.SPLIT={"train":list(SHAPES),"val":["v"],"test":["t"]}
    d.DATA=d.ROOT=Path(".")
    d.nnUNetDataset=lambda _,ids:ids
    d.TrainPatches=TrainStub
    d.nnUNetTrainer=NS(get_training_transforms=_augment)
    d.MultiThreadedAugmenter=OrderedWorkerStub
    d.RecoverPaths=RecoverPaths
    d.read=lambda _:{"parameters":{"transforms":[{"class":"example.Spatial"},
                                               {"class":"example.RemoveLabelTransform"}]}}
    spec=importlib.util.spec_from_file_location("parse_run._g1_stub",
                                              Path(__file__).parent/"parse_run"/"g1loader.py")
    m=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{"data_v2":d}):
        spec.loader.exec_module(m)
    return m


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.module=_load()
        self.tr=NS(batch_size=2, oversample_foreground_percent=.33, is_cascaded=False,
                   configuration_manager=NS(patch_size=FINAL,spacing=(.8,)*3,
                                            use_mask_for_norm=False,data_identifier='3d_fullres'),
                   label_manager=NS(foreground_labels=[1],ignore_label=None),
                   _get_deep_supervision_scales=lambda:None,
                   configure_rotation_dummyDA_mirroring_and_inital_patch_size=lambda:(0,False,INITIAL,None))
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache=HardCache(tmp.name,list(SHAPES),"example")
        for k,shape in SHAPES.items():
            p=np.zeros(shape,bool)
            y=np.zeros_like(p)
            p[0,0,0]=True
            y[-1,-1,-1]=True
            self.cache.add(k,p,y)

    def test_order_and_alignment(self):
        a=self.module.make_g1_loader(self.tr,1,self.cache,3)
        b=self.module.make_g1_loader(self.tr,1,self.cache,1)
        self.assertEqual(a.seeds,[2126,2127,2128])
        observed=np.zeros((2,2),int)
        for i in range(500):
            x,y=next(a),next(b)
            self.assertEqual(x["hard_index"],500+i)
            self.assertEqual(x["hard_code"],1+i%2)
            slot=x["hard_slot"]
            observed[slot,i%2]+=1
            self.assertTrue(np.array_equal(x["origins"],y["origins"]))
            self.assertTrue((x["origins"][1-slot]==-2).all())
            rel=np.asarray(x["hard_point"])-x["origins"][slot]-MARGIN
            self.assertTrue(((rel>=0)&(rel<FINAL)).all())
            if i%2:
                self.assertTrue(np.array_equal(x["ordered"][slot],rel[None]))
        self.assertTrue((observed==125).all())

    def test_fallback_and_rejection(self):
        y=np.zeros(SHAPES['one'],bool)
        self.cache.add('one',y,y)
        it=self.module.make_g1_loader(self.tr,0,self.cache)
        for code in [-1,-2]:
            x=next(it)
            self.assertEqual(x["hard_code"],code)
            self.assertEqual(x["hard_point"],(-1,-1,-1))
            self.assertTrue((x["origins"]==-2).all())
            self.assertEqual(x["keys"],tuple(SHAPES))
        self.cache.add('one',y[1:],y[1:])
        with self.assertRaises(ValueError):
            next(self.module.make_g1_loader(self.tr,0,self.cache))
        self.module.d2.SPLIT["val"]=["two"]
        with self.assertRaises(ValueError):
            self.module.make_g1_loader(self.tr,0,self.cache)


if __name__=="__main__":
    unittest.main(verbosity=2)
