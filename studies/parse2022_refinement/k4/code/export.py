import sys, os, time, json, gc
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from k4_io import name, image, paths, train, val, root, out, save_np
from k23.project import Project,predictor
from k23.worker import restore_selected
from k23.profile import refine
from krun.inference import _native_channel, validation_ct
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape as convert

class Maps(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,x):
        y,a=self.net(x,return_aux=True)
        s=nn.functional.interpolate(a['score'],size=x.shape[2:],mode='trilinear',align_corners=False)
        return torch.cat([y,a['b'].to(y.dtype)/4,s.to(y.dtype)/8],dim=1)

@torch.inference_mode()
def one(i,pr,pred,wall,path):
    src=paths(i)
    key=(train+val)[i]
    t=time.monotonic()
    anchor,geo=image(src['v'])
    sp=np.asarray(geo[1][::-1])
    if i<64:
        item=pr.dataset.load_case(key)
        x=np.array(item[0],dtype=np.float32,order='C',copy=True)
        props={k:item[-1][k] for k in ('spacing','sitk_stuff','bbox_used_for_cropping','shape_before_cropping','shape_after_cropping_and_before_resampling')}
        del item
    else:
        x,props=validation_ct(pr.source/key,src['ct'],pr.v.PLANS)
    g=props['sitk_stuff']
    if not all(np.allclose(g[k],q,atol=1e-5,rtol=0) for k,q in zip(['spacing','origin','direction'],geo[1:])):
        raise ValueError('CT and prediction geometry mismatch')
    manager=pred.label_manager
    try:
        pred.label_manager=SimpleNamespace(num_segmentation_heads=4)
        z=pred.predict_sliding_window_return_logits(torch.from_numpy(np.ascontiguousarray(x))).cpu()
    finally:
        pred.label_manager=manager
    del x
    if z.shape[0]!=4: raise RuntimeError('expected two segmentation and two feature channels')
    t1=time.monotonic()
    k3=convert(z[:2],pr.v.PLANS,pr.v.CFG,manager,props,return_probabilities=False,num_threads_torch=2)
    k3=np.asarray(k3,dtype=bool)
    assert k3.shape==anchor.shape and k3.any()
    mism=0
    if i<64:
        ct,_=image(src['ct'],geo,ct=True)
        k2,_=refine(wall,ct,anchor,sp,pr.site.skeleton_coordinates,pr.device)
        del ct
    else:
        k2,_=image(src['k'],geo)
        stored,_=image(src['p'],geo)
        mism=int(np.count_nonzero(stored!=k3))
        if mism>max(20,int(.0001*stored.sum())):raise ValueError('large K3 replay difference: '+str(mism))
        k3=stored
    a2=np.flatnonzero(k2!=anchor)
    a3=np.flatnonzero(k3!=anchor)
    del k2,k3
    h,_=image(src['h'],geo)
    j,_=image(src['j'],geo)
    extra=np.flatnonzero((anchor&~h)|(~anchor&j))
    idx=np.union1d(np.union1d(a2,a3),extra)
    del h,j,extra
    aux=np.empty((len(idx),2),np.float32)
    for ch,factor in [(0,4.),(1,8.)]:
        aux[:,ch]=factor*_native_channel(z[2+ch:3+ch],props,pr.v.PLANS,pr.v.CFG).ravel()[idx]
    if not np.isfinite(aux).all():raise ValueError('nonfinite local features')
    save_np(path,k2=a2,k3=a3,aux_idx=idx,aux=aux,replay_diff=mism)
    print(time.strftime('%F %T'),'DONE',name(i),'K2',len(a2),'K3',len(a3),'replay_diff',mism,
          'gpu_s',round(t1-t,1),'case_s',round(time.monotonic()-t,1),'peakMiB',int(torch.cuda.max_memory_reserved()/2**20),flush=True)

def main():
    lane=int(sys.argv[1])
    pr=Project(SimpleNamespace(out=root,arm='K3',src=Path(os.environ['SRC']),site=Path(os.environ['WK'])/'K23/site_local.py',f3=Path(os.environ['F3'])))
    for arm,s in [('K2',6000),('K3',10000)]:
        assert json.loads((out/arm/'selected.json').read_text())['step']==s
    wall=restore_selected(pr.core,out/'K2',pr.vsha).to(pr.device).branch
    net=restore_selected(pr.core,out/'K3',pr.vsha).to(pr.device)
    torch.use_deterministic_algorithms(True)
    pred=predictor(pr.v,Maps(net).eval())
    print(time.strftime('%F %T'),'READY',lane,torch.cuda.get_device_name(0),'K2 6000 K3 10000')
    backfill='--backfill' in sys.argv
    for start,end in ((0,64),(64,80)):
        cases=list(range(start+lane,end,2))
        for i in (cases[::-1] if backfill else cases):
            dest=root/'maps'/(name(i)+'.npz')
            if dest.exists():continue
            if backfill and sum(not (root/'maps'/(name(j)+'.npz')).exists() for j in cases if j<i)<3:break
            print(time.strftime('%F %T'),'BEGIN',name(i),flush=True)
            one(i,pr,pred,wall,dest)
            gc.collect()
    print(time.strftime('%F %T'),'COMPLETE',lane)

if __name__=='__main__':main()
