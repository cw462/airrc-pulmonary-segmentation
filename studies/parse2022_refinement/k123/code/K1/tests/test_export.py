"""CPU teacher and native-cache integration checks. All inputs are synthetic."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from krun import export as ex
from krun.toy_ves import ToyVes
from teachers.h3.model import Candidate
from teachers.j3.model import Study

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None


def _compact(core,arm):
    net=(Candidate if arm=='H3' else Study)(core,arm,checkpointing=False)
    net.eval()
    net.deep_supervision=False
    return net,dict(arm=arm,step=2000,teacher_sha256='3'*64,signature='7'*64,
                    student=net.compact())


class TestExport(unittest.TestCase):
    def test_models(self):
        old=torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,old)
        core=ToyVes().eval()
        x=torch.randn(1,1,32,32,32)
        for arm in ('H3','J3'):
            network,state=_compact(core,arm)
            with torch.no_grad():
                next(p for p in network.parameters() if p.requires_grad).add_(.123)
                y=network(x)
                restored=ex._restore(core,state,torch.device('cpu'))
                self.assertTrue(torch.equal(restored(x),y))
                self.assertTrue(all(not p.requires_grad for p in restored.parameters()))
                state['student']['bad.key']=torch.ones(1)
                with self.assertRaises(ValueError):ex._restore(core,state,torch.device('cpu'))

    def test_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'student_02000.pt'
            _,state=_compact(ToyVes(),'J3')
            torch.save(state,path)
            for arm,sha in [('H3','3'*64),('J3','4'*64)]:
                with self.assertRaises(ValueError):ex._load(path,arm,sha)
            state['step']=4000
            torch.save(state,path)
            with self.assertRaises(ValueError):ex._load(path,'J3','3'*64)

    @unittest.skipIf(sitk is None,'Install SimpleITK to run the NIfTI integration test')
    def test_export_resume(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root=Path(tmp)
            raw=root/'raw'
            cache=root/'cache'
            for s in ('imagesTr','labelsTr'):(raw/s).mkdir(parents=True)
            cases=[f'T{i:02d}' for i in range(64)]
            split=dict(train=cases,val=[f'V{i}' for i in range(16)],test=[f'X{i}' for i in range(20)])
            shape=(4,5,7)
            ct=np.arange(np.prod(shape),dtype=np.int16).reshape(shape)
            gt=(ct>70).astype(np.uint8)
            def save(z,dst):
                image=sitk.GetImageFromArray(z)
                image.SetSpacing((.6,.7,.8))
                sitk.WriteImage(image,str(dst))
            for case in cases:
                save(ct,raw/'imagesTr'/(case+'_0000.nii.gz'))
                save(gt,raw/'labelsTr'/(case+'.nii.gz'))
            core=ToyVes().eval()
            h3,j3=root/'h3.pt',root/'j3.pt'
            for arm,path in [('H3',h3),('J3',j3)]:
                _,state=_compact(core,arm)
                torch.save(state,path)
            data=dict(spacing=(.8,.7,.6), sitk_stuff=dict(spacing=(.6,.7,.8),
                origin=(0.,)*3,direction=(1,0,0,0,1,0,0,0,1)),shape_before_cropping=shape,
                shape_after_cropping_and_before_resampling=shape,
                bbox_used_for_cropping=[[0,j] for j in shape],class_locations='never forward')
            used=[]
            def load(case):
                self.assertIn(case,cases)
                used.append(case)
                return ct[None],gt[None],None,data
            def slide(x):
                self.assertEqual(tuple(x.shape),(1,*shape))
                if len(used)==3:raise RuntimeError('simulated interruption')
                return torch.cat((70.-x,x-70.))
            def native(logits,plans,cfg,lm,props,**kwargs):
                self.assertNotIn('class_locations',props)
                return logits.argmax(0).numpy().astype(np.uint8)
            def factory(name,model,*args):
                return SimpleNamespace(network=model,tile_step_size=.5,use_mirroring=False,
                    label_manager=SimpleNamespace(num_segmentation_heads=2),
                    predict_sliding_window_return_logits=slide)
            def writer():
                return SimpleNamespace(write_seg=lambda a,p,metadata:save(a,p))
            plans=SimpleNamespace(image_reader_writer_class=writer,transpose_backward=(0,1,2))
            v=SimpleNamespace(SPLIT=split,PLANS=plans,CFG=SimpleNamespace(
                spacing=(.8,)*3,patch_size=(128,)*3),SET=None,predictor_for=factory)
            project=SimpleNamespace(v=v,core=core,vsha='3'*64,protocol_id='test-fixture',
                                    dataset=SimpleNamespace(load_case=load),train=cases,
                                    device=torch.device('cpu'))
            nn=SimpleNamespace(convert_predicted_logits_to_segmentation_with_correct_shape=native)
            with patch.dict(sys.modules,{'nnunetv2.inference.export_prediction':nn}):
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                    ex.export(project,cache,h3,j3,raw)
                self.assertFalse((cache/'EXPORT_READY.json').exists())
                record=ex.export(project,cache,h3,j3,raw)
                self.assertEqual(len(record['files']),320)
                self.assertEqual(record['n_predictions'],192)
                self.assertEqual(record['cache_id'],ex.signature({k:record[k] for k in ex.KEYS}))
                self.assertEqual(ex.export(project,cache,h3,j3,raw),record)
                self.assertEqual(len(used),193)  # exactly one failed attempt
                self.assertEqual(used.count(cases[0]),3)
                (cache/'h3_02000'/(cases[4]+'.nii.gz')).write_bytes(b'broken')
                with self.assertRaisesRegex(ValueError,'changed'):
                    ex.export(project,cache,h3,j3,raw)


if __name__=='__main__':
    unittest.main()
