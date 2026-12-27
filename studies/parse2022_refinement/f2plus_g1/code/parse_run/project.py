"""Real integration with the data_v2/val_v2 files of the supplied PARSE project."""
import gc, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from .common import signature,digest,check_split,table,write
from .hard import HardCache


def load_site(path):
    path=Path(path).resolve()
    spec=importlib.util.spec_from_file_location("parse_local_metrics",str(path))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    if not (callable(getattr(mod,'score_case',None)) or callable(getattr(mod,'branch_ids',None))):
        raise ValueError("Bind the project's existing scorer using site_branch_maps.py or score_case()")
    return mod


def predictor(v,core):
    pred=v.predictor_for('VesMamba',core,v.PLANS,v.CFG,v.SET)
    if getattr(pred,'tile_step_size',None)!=.5 or getattr(pred,'use_mirroring',None) is not False:
        raise RuntimeError('Confirm original V predictor step 0.5 and mirroring disabled')
    return pred


class Project:
    demo=False
    def __init__(self,args):
        self.root=Path(args.out)
        src=Path(args.src).resolve()
        sys.path[:0]=[str(src),str(Path(args.site).resolve().parent)]
        import data_v2 as data
        import val_v2 as v
        if Path(v.__file__).resolve()!=src/'val_v2.py' or Path(data.__file__).resolve()!=src/'data_v2.py':
            raise ValueError("Resolved modules do not match --src")
        self.v,self.data=v,data
        self.site=load_site(args.site)
        self.device=torch.device('cuda',0)
        v.start()
        self.train,self.val=check_split(v.SPLIT)
        if list(v.VAL)!=self.val or list(data.SPLIT["train"])!=self.train:
            raise ValueError("Data loader and evaluator disagree on case order")
        if tuple(v.CFG.patch_size)!=(128,)*3 or not np.allclose(v.CFG.spacing,.8):
            raise ValueError("Wrong V configuration. Require 128^3 patches and 0.8 mm")
        self.tr=data.make_trainer(self.device)
        self.tr.work=self.root
        if self.tr.batch_size!=2:
            raise ValueError("Set original trainer batch size to 2")
        ckpt=Path(v.read(v.V/'training_complete.json')['checkpoint'])
        core,meta=v.original()
        if meta.get('optimizer_steps')!=90000 or meta.get('group')!='VesMamba':
            raise ValueError("Wrong checkpoint")
        self.vsha=digest(ckpt)
        if self.vsha != v.read(src/'f23_20261226/results/F3/config.json')['source_sha256']:
            raise ValueError('V90k differs from F23')
        split_id=meta['split_sha256']
        del meta
        self.core=core.to(self.device).eval()
        deep=self.core.decoder.deep_supervision
        self.core.decoder.deep_supervision=False
        check=predictor(v,self.core)
        del check
        self.core.decoder.deep_supervision=deep
        self.source=v.DATA/v.CFG.data_identifier
        files=[]
        for k in self.train:
            if not (data.HERE/'paths'/(k+'.npz')).is_file():
                raise FileNotFoundError("Missing training paths. Reuse the original train-only paths_v2 cache")
            fps=[self.source/(k+ext) for ext in ('.npy','_seg.npy','.npz','.pkl')]
            fps.append(data.HERE/'paths'/(k+'.npz'))
            files.append([(a.name,a.stat().st_size,a.stat().st_mtime_ns) for a in fps if a.exists()])
        self.fingerprint=signature(dict(weights=self.vsha,split=split_id,order=v.SPLIT,
            train_metadata=files,plans=v.PLANS.plans,protocol="0.8-128-0.50-noTTA-FP16-2026",
            loader=digest(src/'data_v2.py'),validator=digest(src/'val_v2.py'),
            site=digest(args.site),version=torch.__version__))
        self.cache=None

    @torch.no_grad()
    def prepare(self,arm):
        if arm!='G1':
            return
        v=self.v
        cache=self.cache=HardCache(self.root/'train_cache',self.train,self.fingerprint)
        ds=self.data.nnUNetDataset(str(self.source),self.train)
        d=self.core.decoder
        was=d.deep_supervision
        d.deep_supervision=False
        start=time.monotonic()
        diag=[]
        try:
            pred=predictor(v,self.core)
            for n,k in enumerate(self.train,1):
                if not cache.has(k):
                    # Same load_case and array grid as TrainPatches. No native-grid resampling.
                    x,y,_=ds.load_case(k)
                    if x.ndim!=4 or x.shape[0]!=1 or x.shape!=y.shape:
                        raise ValueError("Expected aligned training CT and label [1,Z,Y,X]")
                    with torch.autocast("cuda",dtype=torch.float16):
                        logits=pred.predict_sliding_window_return_logits(
                            torch.from_numpy(np.array(x,dtype=np.float32,copy=True)))
                    if tuple(logits.shape)!=(2,*x.shape[1:]) or not torch.isfinite(logits).all():
                        raise ValueError("Invalid 2-channel prediction in preprocessed space")
                    mask=(logits[1]>logits[0]).cpu().numpy()
                    cache.add(k,mask,y[0],valid=y[0]>=0)
                    del logits,mask,x,y
                diag.append(cache.counts(k))
                write(self.root/arm/'cache_status.json',dict(done=n,seconds=time.monotonic()-start))
                print('G1 cache',n,'/64',flush=True)
        finally:
            d.deep_supervision=was
            torch.cuda.empty_cache()
        totals={key:sum(o[key] for o in diag) for key in diag[0]}
        if not totals['fp_voxels'] or not totals['fn_voxels']:
            raise ValueError("No training FP/FN found; verify correspondence of the train data and logits")
        write(self.root/arm/'cache_totals.json',totals)
        self.cache=HardCache(self.root/'train_cache',self.train,self.fingerprint)

    def loader(self,arm,block):
        if arm=='F2plus':
            return self.data.make_loader(self.tr,block,workers=3)
        from .g1loader import make_g1_loader
        return make_g1_loader(self.tr,block,self.cache,workers=3)

    @torch.no_grad()
    def validate(self,net,arm,step,verify_zero=False):
        from .metrics import score_with_site
        v=self.v
        directory=self.root/arm
        folder=directory/('validation_%05d'%step)
        directory.mkdir(parents=True,exist_ok=True)
        if step==0:
            v.validate(net.core.eval(),folder,90000)
            if verify_zero:
                v.validate(net.eval(),directory/'zero_student',0)
        else:
            v.validate(net.eval(),folder,step)
        reader=v.PLANS.image_reader_writer_class()
        rows=[]
        changes=[]
        for i,k in enumerate(self.val,1):
            def load(p):
                a,props=reader.read_seg(str(p/(k+'.nii.gz')))
                return a[0],props
            gt,ref=load(v.LABELS)
            mask,info=load(folder/'masks')
            if mask.shape!=gt.shape or info['sitk_stuff']!=ref['sitk_stuff']:
                raise RuntimeError('Stored masks and truth not on same native grid')
            if verify_zero:
                zero,grid=load(directory/'zero_student'/'masks')
                if grid['sitk_stuff']!=ref['sitk_stuff'] or not np.array_equal(mask,zero):
                    raise RuntimeError("Initial whole-case output differs from same-card V")
                del zero
            scored=score_with_site(mask,gt,ref['spacing'],k,self.site)
            rows.append(dict(case=f'V{i:02d}',**scored))
            print('SCORED',arm,step,i,flush=True)
            if step:
                from .edits import transitions
                compare=[("V90k",self.root/("G1" if arm=="G1D" else arm)/"validation_00000")]
                if arm=="G1D":
                    compare.append(("G1",self.root/"G1"/("validation_%05d"%step)))
                for label,source in compare:
                    other,props=load(source/'masks')
                    if props['sitk_stuff']!=ref['sitk_stuff']:
                        raise ValueError("Editing comparison requires identical native grids")
                    changes.append(dict(case=f'V{i:02d}',reference=label,
                                        **transitions(other,mask,gt,ref['spacing'])))
                    del other
            del mask,gt
        if changes:
            table(directory/f"edits_{step:05d}.csv",changes)
        if len(rows)!=16:
            raise ValueError("Missing cases")
        if step==0:
            baseline=np.array([np.mean([r[key] for r in rows]) for key in ('dice','bdr80','hd95')])
            expected=[87.67271588015736,81.1700602821909,3.427141239758813]
            if np.any(np.abs(baseline-expected)>np.array([.01,.05,.01])):
                raise RuntimeError(f'Baseline mismatch {baseline}. Check the V weights, F23 scorer, grids and hardware.')
        gc.collect()
        return rows
