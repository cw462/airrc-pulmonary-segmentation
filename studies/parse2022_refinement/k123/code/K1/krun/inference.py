"""Single-pass native-grid inference. No labels, teacher predictions or lookup tables."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.special import expit
import torch
from .pieces import pieces
from .common import table

POLICY=dict(d_ref=.88,proposal=.50,add_min=.12,drop_min=.16,
            add_risk=.20,drop_risk=.10,cell_mm=6.4)


def route(v, spacing, field, disabled=False, audit=None):
    """field(i) returns one aligned native logit, never a target. 0..5 are
    add/drop proposals, add/drop foreground evidence, add/drop risks.
    Only sparse action arrays survive between fields.
    """
    if v.ndim!=3 or v.dtype!=np.bool_ or not v.any():
        raise ValueError('Need a nonempty 3D V90k mask')
    if len(spacing)!=3 or not np.all(np.isfinite(spacing)) or min(spacing)<=0:
        raise ValueError('Bad native spacing')
    policy=POLICY
    result=v.copy(order='C')
    log={}
    def get(i):
        a=np.asarray(field(i))
        if a.shape!=v.shape or not all(np.isfinite(z).all() for z in a):
            raise ValueError('Nonfinite or misaligned K1 field')
        return a
    for j,name in enumerate(('add','drop')):
        # logit >= 0 is the fixed proposal threshold 0.5.
        proposals=get(j)
        cand=(proposals>=0)
        cand &= (v if j else ~v)
        indices=np.flatnonzero(cand)
        if audit is not None:audit[name]=indices
        del cand,proposals
        # Large supports are processed in disjoint, cell-aligned depth slabs.
        # All voxels in a physical cell must belong to the same slab.
        take=[]
        n=good=0
        if indices.size:
            q=expit(get(j+2).ravel()[indices].astype(np.float32))
            risk=expit(get(j+4).ravel()[indices].astype(np.float32))
            depths=indices//(v.shape[1]*v.shape[2])
            groups=np.floor(depths*float(spacing[0])/policy['cell_mm']+1e-9).astype(int)
            starts=np.r_[0,np.flatnonzero(groups[1:]!=groups[:-1])+1,len(indices)]
            for a,b in zip(starts[:-1],starts[1:]):
                loc=indices[a:b]
                g=pieces(loc,v.shape,spacing,policy['cell_mm'])
                count=np.bincount(g)
                mean=lambda x: np.bincount(g,weights=x[a:b])/count
                u=(1 if j==0 else -1)*(2*mean(q)-policy['d_ref'])
                if j==0:
                    danger=mean(risk)
                else:
                    danger=np.zeros(len(count),np.float32)
                    np.maximum.at(danger,g,risk[a:b])
                ok=(u>policy[name+'_min']) & (danger<policy[name+'_risk'])
                if disabled:ok.fill(False)
                n+=len(count)
                good+=int(ok.sum())
                take.append(loc[ok[g]])
        chosen=np.concatenate(take) if take else np.array([],int)
        result.ravel()[chosen]=(j==0)
        log['n_'+name]=n
        log['allow_'+name]=good
        log['deleted_vox' if j else 'added_vox']=int(chosen.size)
        log['candidate_'+name+'_vox']=int(indices.size)
    if not result.any():raise ValueError('Empty K1 segmentation')
    return result,log


def _native_channel(z,props,plans,cfg):
    # Use the same probability resampler as the V exporter. No sigmoid until
    # the native logits have been reconstructed. Fill outside crop as rejected.
    cropped=tuple(props['shape_after_cropping_and_before_resampling'])
    spacing=[props['spacing'][i] for i in plans.transpose_forward]
    val=cfg.resampling_fn_probabilities(z,cropped,cfg.spacing,spacing)
    val=np.asarray(val)
    if val.shape!=(1,*cropped):raise ValueError('Resampler channel layout')
    out=np.full(tuple(props['shape_before_cropping']),-20.,dtype=np.float32)
    box=tuple(slice(int(a),int(b)) for a,b in props['bbox_used_for_cropping'])
    out[box]=val[0]
    return out.transpose(plans.transpose_backward)


def validation_ct(preprocessed,image,plans):
    import pickle
    from .export import _grid,_same_grid
    if Path(image).name!=preprocessed.name+'_0000.nii.gz':
        raise ValueError('CT key mismatch')
    with preprocessed.with_suffix('.pkl').open('rb') as stream:
        geom=pickle.load(stream)
    props={name:geom[name] for name in ('spacing','sitk_stuff','bbox_used_for_cropping',
           'shape_before_cropping','shape_after_cropping_and_before_resampling')}
    raw_shape=tuple(props['shape_before_cropping'][i] for i in plans.transpose_backward)
    header=props['sitk_stuff']
    _same_grid((raw_shape[::-1],header['spacing'],header['origin'],header['direction']),_grid(image))
    data=np.load(str(preprocessed)+'.npy',mmap_mode='r')
    if data.dtype!=np.float16:
        raise ValueError('Expected the frozen PARSE2022 image cache')
    return np.asarray(data,dtype=np.float32),props


@torch.inference_mode()
def predict_case(pred,net,image,plans,cfg,step,audit=None,preprocessed=None):
    """Use a local nnUNetPredictor created by val_v2.predictor_for."""
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    if pred.network is not net or pred.use_mirroring or pred.tile_step_size!=.5:
        raise ValueError('Require the original uncompiled, unmirrored half-step predictor')
    if net.training or net.deep_supervision or not Path(image).is_file():
        raise ValueError('K1 inference requires eval mode and a native CT image')
    if preprocessed is None:
        prep=cfg.preprocessor_class(verbose=False)
        x,_,props=prep.run_case([str(image)],None,plans,cfg,pred.dataset_json)
        x=x.astype(np.float16).astype(np.float32)
    else:
        # Use exactly the image array and native geometry read by val_v2.validate.
        x,props=validation_ct(preprocessed,image,plans)
    if x.ndim!=4 or x.shape[0]!=1:raise ValueError('Expected a single preprocessed channel')
    manager=pred.label_manager
    if manager.num_segmentation_heads!=2 or getattr(manager,'has_regions',False):
        raise ValueError('Require ordinary 2-class logits')
    # Only the allocation count changes. Restore the actual binary label manager
    # before converting the untouched first two logits to a hard V mask.
    try:
        pred.label_manager=SimpleNamespace(num_segmentation_heads=8)
        z=pred.predict_sliding_window_return_logits(torch.from_numpy(np.ascontiguousarray(x))).cpu()
    finally:
        pred.label_manager=manager
    if tuple(z.shape)!=(8,*x.shape[1:]):raise ValueError('Expected 8-channel slide')
    del x
    if not all(np.isfinite(np.asarray(slab)).all() for channel in z for slab in channel):
        raise ValueError('NaN or Inf in the full-volume slide')
    v=convert_predicted_logits_to_segmentation_with_correct_shape(
        z[:2],plans,cfg,manager,props,return_probabilities=False,num_threads_torch=2)
    v=np.asarray(v,dtype=bool)
    def field(i):return _native_channel(z[2+i:3+i],props,plans,cfg)
    final,log=route(v,props['spacing'],field,disabled=(step==0),audit=audit)
    return v,final,props,log


def validate_native(project,net,dst,step):
    from .project import predictor
    v=project.v
    dest=dst/'masks'
    dest.mkdir(parents=True,exist_ok=False)
    pred=predictor(v,net.eval())
    reader=v.PLANS.image_reader_writer_class()
    logs=[]
    for i,k in enumerate(project.val,1):
        image=project.images/(k+'_0000.nii.gz')
        audit={} if step else None
        anchor,result,props,log=predict_case(pred,net,image,v.PLANS,v.CFG,step,audit=audit,preprocessed=project.source/k)
        if step:
            np.savez(dst/f'proposal_{i:02d}.npz',**audit)
            del audit
        # The old V replay is used for equality audit only, never as an input.
        saved,old=reader.read_seg(str(project.root/'validation_00000'/'masks'/(k+'.nii.gz')))
        if (saved.shape!=(1,*anchor.shape) or not np.array_equal(anchor,saved[0]) or
                old['sitk_stuff']!=props['sitk_stuff']):
            raise RuntimeError(f'Anchor mismatch V{i:02d}. Check preprocessing, export, precision and original model')
        if not step and not np.array_equal(anchor,result):raise AssertionError('Zero-step changed V')
        reader.write_seg(result.astype(np.uint8),str(dest/(k+'.nii.gz')),props)
        logs.append(dict(case=f'V{i:02d}',step=step,**log))
        del anchor,result,saved
        print('K1_NATIVE',step,i,flush=True)
    table(project.root/f'actions_{step:05d}.csv',logs)
