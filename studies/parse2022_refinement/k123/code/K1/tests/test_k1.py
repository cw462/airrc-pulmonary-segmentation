import json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
import numpy as np
from krun.toy_ves import ToyVes
from krun.model import Study,optimizer_for
from krun.loss import refine_loss
from krun.inference import route,predict_case,_native_channel
from krun.support import coverage
from krun.worker import run,restore_selected

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        torch.set_num_threads(2)
    def test_exact_up2(self):
        from krun.model import up2
        x=torch.randn(1,2,4,5,3,requires_grad=True)
        a=up2(x)
        b=torch.nn.functional.interpolate(x,scale_factor=2,mode='trilinear',align_corners=False)
        torch.testing.assert_close(a,b)
        g=torch.randn_like(a)
        torch.testing.assert_close(torch.autograd.grad(a,x,g)[0],torch.autograd.grad(b,x,g)[0])
    def test_frozen_anchor_and_all_heads(self):
        net=Study(ToyVes())
        opt=optimizer_for(net)
        x=torch.randn(2,1,32,32,32)
        y=x>0
        v=x>.2
        t=dict(valid=torch.ones_like(v),v=v,add=(~v)&(x>-.1),drop=(x<.4)&v,
               center=x>.3,far=x<-.05,dice=torch.tensor([.88,.9]))
        original=net.core(x).clone()
        for k in range(2):
            opt.zero_grad()
            out=net(x)
            self.assertTrue(torch.equal(original,out[:,:2]))
            a,b,_=refine_loss(out,y,t)
            (a+b).backward()
            self.assertTrue((net.branch.output.weight.grad.flatten(1).abs().sum(1)>0).all())
            self.assertGreater(net.branch.high[0].weight.grad.abs().max(),0)
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in net.core.parameters()))
            opt.step()
        self.assertTrue(torch.equal(original,net.core(x)))
        self.assertFalse(net.core.training)
        self.assertFalse(net.core.decoder.decoder_blocks[-1]._forward_hooks)
    def test_loss_rejects_invalid_candidate_and_uses_dice(self):
        x=torch.randn(1,1,8,8,8)
        y=x>0
        v=x>.3
        t=dict(valid=torch.ones_like(v),v=v,add=~v,drop=v,center=x>.4,far=x<-.2)
        z=torch.zeros(1,8,8,8,8,requires_grad=True)
        def g(d):
            a,b,_=refine_loss(z,y,dict(t,dice=torch.tensor([d])))
            return torch.autograd.grad(a+b,z)[0]
        self.assertFalse(torch.equal(g(.75),g(.94)))
        t['add']=v
        with self.assertRaises(ValueError):g(.9)
    def test_route(self):
        v=np.zeros((32,32,32),bool)
        v[8:20,5,5]=True
        fields=np.full((6,*v.shape),-8.)
        fields[0,6:8,5,5]=8
        fields[2,6:8,5,5]=8
        fields[1,8:10,5,5]=8
        z,log=route(v,(.8,)*3,fields.__getitem__,True)
        self.assertTrue(np.array_equal(v,z))
        z,log=route(v,(.8,)*3,fields.__getitem__)
        self.assertEqual((log['added_vox'],log['deleted_vox']),(2,2))
        self.assertTrue(z[6,5,5] and not z[8,5,5])
        fields[5,8,5,5]=8.
        audit={}
        z,log=route(v,(.8,)*3,fields.__getitem__,audit=audit)
        self.assertEqual(log['deleted_vox'],0)
        self.assertTrue((v<=z).all())
        ceiling=coverage(z,v,z,**audit)
        self.assertEqual(ceiling['oracle_voxel_dice_GT_only'],100.)
        fields[4,6,5,5]=8.
        z,_=route(v,(.8,)*3,fields.__getitem__)
        self.assertTrue(np.array_equal(v,z))
    def test_inference_native(self):
        shape=(8,9,10)
        x=np.random.default_rng(12).normal(size=(1,*shape)).astype('float32')
        props=dict(shape_after_cropping_and_before_resampling=shape,spacing=(.9,.8,1.),
                   shape_before_cropping=(10,10,12),bbox_used_for_cropping=[[1,9],[0,9],[2,12]])
        plans=NS(transpose_forward=[2,0,1],transpose_backward=[1,2,0])
        class Prep:
            def __init__(self,verbose):pass
            def run_case(self,images,seg,p,c,d):
                assert seg is None
                return x,None,props
        cfg=NS(preprocessor_class=Prep,spacing=[.8]*3,resampling_fn_probabilities=lambda a,*_:a)
        mgr=NS(num_segmentation_heads=2)
        net=NS(training=False,deep_supervision=False)
        def slide(t):
            self.assertEqual(pred.label_manager.num_segmentation_heads,8)
            f=torch.full((8,*shape),-12.)
            f[:2]=torch.cat((-t,t),0)
            return f
        pred=NS(network=net,label_manager=mgr,dataset_json={},use_mirroring=False,
                 tile_step_size=.5,predict_sliding_window_return_logits=slide)
        def conversion(z,p,c,m,pr,**kw):
            self.assertIs(m,mgr)
            return _native_channel(z[1:2],pr,p,c)>0
        mods={'nnunetv2.inference.export_prediction':NS(convert_predicted_logits_to_segmentation_with_correct_shape=conversion)}
        with patch.dict(sys.modules,mods):
            orig,seg,pr,log=predict_case(pred,net,__file__,plans,cfg,2000)
            self.assertEqual(orig.shape,(10,12,10))
            self.assertTrue(np.array_equal(orig,seg))
            np.testing.assert_array_equal(orig[:9,2:,1:9],(x[0]>0).transpose(1,2,0))
            self.assertIs(pred.label_manager,mgr)
    def test_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            def args(k,interrupt=False):
                return NS(arm='K1',out=Path(tmp)/k,demo=True,interrupt=interrupt)
            run(args('a'))
            with self.assertRaises(InterruptedError):run(args('b',True))
            run(args('b'))
            def load(k):return torch.load(Path(tmp)/k/'student_00002.pt',map_location='cpu',weights_only=True)['student']
            a,b=load('a'),load('b')
            self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
            net=restore_selected(ToyVes(),Path(tmp)/'b','synthetic-only-2026')
            self.assertTrue(all(torch.equal(v,b[k]) for k,v in net.compact().items()))
            self.assertFalse(net.training)

if __name__=='__main__':unittest.main()
