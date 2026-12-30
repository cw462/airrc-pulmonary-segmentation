"""One volume pass through the shared V encoder for H1 and M1, native-grid sparse export."""
import os,sys,time,fcntl,json,gc
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from torch import nn
import numpy as np
from scipy.ndimage import map_coordinates
from lrun.project import Project,predictor
from lrun.model import Study
from lrun.inference import validation_ct
from lrun.data import native_to_grid
from h1run.worker import restore_selected
from k4_io import paths,name,image,root as k4,train,val,save_np
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape as convert
from capture import refine

root=Path(os.environ['M2'])
m1=Path(os.environ['M1'])
def log(*a):print(time.strftime('%F %T'),*a,flush=True)

class Joint(nn.Module):
    def __init__(self,h,m):
        super().__init__()
        self.h=h
        self.m=m
    def forward(self,x):
        feats=[]
        base=[]
        handles=[block.register_forward_hook(lambda _,i,o:feats.append(o.detach())) for block in self.h.decoder.decoder_blocks[-3:]]
        handles.append(self.h.decoder.register_forward_hook(lambda _,i,o:base.append(o[0] if isinstance(o,(tuple,list)) else o)))
        try:
            h,_=self.h(x,return_aux=True)
        finally:
            for t in handles:t.remove()
        assert len(feats)==3 and len(base)==1 and h.shape==base[0].shape
        aux=self.m.branch.context(x,base[0],feats)
        return torch.cat([base[0],aux.to(base[0].dtype),h.to(base[0].dtype)],dim=1)

def setup():
    inputs=json.loads((m1/'results/m1_job.json').read_text())['identity']['inputs']
    inputs={k:(Path(v) if v else None) for k,v in inputs.items()}
    pr=Project(NS(arm='M1',out=root,site=m1/'M1/site_local.py',**inputs))
    assert pr.train==train and pr.val==val
    cfg=json.loads((m1/'results/M1/config.json').read_text())
    assert pr.input_id==cfg['input_id'] and pr.protocol_id==cfg['protocol_id']
    state=torch.load(m1/'results/M1/student_06000.pt',map_location='cpu',weights_only=True)
    assert state['step']==6000 and state['signature']==cfg['signature'] and state['teacher_sha256']==pr.vsha
    m=Study(pr.core,'M1')
    m.restore(state['student'])
    m=m.to(pr.device).eval()
    h=restore_selected(pr.core,root/'H1',pr.vsha).to(pr.device).eval()
    h.checkpointing=False
    torch.use_deterministic_algorithms(True)
    pred=predictor(pr.v,Joint(h,m).eval())
    return pr,m,pred

@torch.inference_mode()
def one(i,pr,m,pred,dest):
    start=time.monotonic()
    key=(train+val)[i]
    src=paths(i)
    anchor,geo=image(src['v'])
    sp=np.array(geo[1][::-1])
    if i<64:
        item=pr.dataset.load_case(key)
        x=np.array(item[0],dtype=np.float32,order='C',copy=True)
        props={k:item[-1][k] for k in ('spacing','sitk_stuff','bbox_used_for_cropping','shape_before_cropping','shape_after_cropping_and_before_resampling')}
        del item
    else:
        x,props=validation_ct(pr.source/key,src['ct'],pr.v.PLANS)
    for j,k in enumerate(('spacing','origin','direction'),1):
        assert np.allclose(props['sitk_stuff'][k],geo[j],atol=1e-5,rtol=0)
    manager=pred.label_manager
    try:
        pred.label_manager=NS(num_segmentation_heads=10)
        z=pred.predict_sliding_window_return_logits(torch.from_numpy(np.ascontiguousarray(x))).cpu()
    finally:
        pred.label_manager=manager
    del x
    gpu=time.monotonic()-start
    assert z.shape[0]==10
    def seg(v):
        s=convert(v,pr.v.PLANS,pr.v.CFG,manager,props,return_probabilities=False,num_threads_torch=2)
        return np.asarray(s,dtype=bool)
    v=seg(z[:2])
    diff=int((v!=anchor).sum())
    if (i>=64 and diff) or diff>max(64,int(.001*anchor.sum())):raise ValueError('V90k replay difference '+str(diff))
    del v
    h=seg(z[8:])
    hidx=np.flatnonzero(h!=anchor)
    del h
    ct,_=image(src['ct'],geo,ct=True)
    trace={}
    mask,_=refine(m,z[:8],ct,anchor,sp,props,pr.v.PLANS.transpose_forward,pr.site.skeleton_coordinates,trace=trace)
    del ct
    midx=np.flatnonzero(mask!=anchor)
    if i>=64:
        old,_=image(m1/'results/M1/validation_06000/masks'/(key+'.nii.gz'),geo)
        mdiff=int((mask!=old).sum())
        if mdiff:raise ValueError('M1 replay mismatch '+str(mdiff))
        del old
    del mask
    with np.load(k4/'data'/('core_'+name(i)+'.npz'),allow_pickle=False) as f: kidx=f['idx']
    union=np.unique(np.concatenate([hidx,midx,kidx,trace['near']]))
    coords=np.column_stack(np.unravel_index(union,anchor.shape))
    grid=native_to_grid(coords,props,pr.v.PLANS.transpose_forward,z.shape[1:])
    logits=[]
    for ch in [0,1,8,9]:
        logits.append(map_coordinates(z[ch].float().numpy(),grid.T,order=1,mode='nearest',prefilter=False))
    margins=np.stack([logits[1]-logits[0],logits[3]-logits[2]],1)
    keys=trace['index']
    assert np.all(np.diff(keys)>0)
    loc=np.searchsorted(keys,union)
    valid=(loc<len(keys)) & (keys[np.minimum(loc,len(keys)-1)]==union)
    values=np.zeros((len(union),trace['values'].shape[1]),np.float16)
    values[valid]=trace['values'][loc[valid]]
    assert np.isfinite(margins).all() and np.isfinite(values).all()
    seconds=time.monotonic()-start
    save_np(dest,idx=union.astype('int32'),margin=margins.astype('float16'),mfeat=values,valid=valid,
            h=np.isin(union,hidx),m=np.isin(union,midx),replay_diff=diff,
            inference_s=gpu,elapsed=seconds,device=int(sys.argv[1]))
    log('DONE',name(i),'H1',len(hidx),'M1',len(midx),'union',len(union),'diff',diff,'gpu_s',round(gpu,1),
        'case_s',round(seconds,1),'peakMiB',int(torch.cuda.max_memory_reserved()/2**20))

def main():
    lane=int(sys.argv[1])
    order=list(range(64,80))+list(range(64))
    if lane:order=list(reversed(range(64,80)))+list(reversed(range(64)))
    pr,m,pred=setup()
    log('READY',lane,torch.cuda.get_device_name())
    for i in order:
        dest=root/'maps'/(name(i)+'.npz')
        if dest.exists():continue
        with (root/'locks'/name(i)).open('w') as fd:
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if dest.exists():continue
            log('BEGIN',name(i))
            one(i,pr,m,pred,dest)
            gc.collect()
    log('LANE_DONE',lane)
if __name__=='__main__':main()
