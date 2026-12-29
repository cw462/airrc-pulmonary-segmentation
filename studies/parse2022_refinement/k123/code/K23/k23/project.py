"""Real integration with the data_v2/val_v2 files of the supplied PARSE project."""
import gc, importlib.util, sys
from pathlib import Path
import numpy as np
import torch
from .common import signature,digest,check_split,table,write



def load_site(path):
    path=Path(path).resolve()
    spec=importlib.util.spec_from_file_location("parse_local_metrics",str(path))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    if not callable(getattr(mod,'score_case',None)):
        raise ValueError("Require score_case() from the same F23 native-grid evaluation")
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
        self.arm=args.arm
        src=Path(args.src).resolve()
        sys.path[:0]=[str(src),str(Path(args.site).resolve().parent)]
        import data_v2 as data
        import val_v2 as v
        if Path(v.__file__).resolve()!=src/'val_v2.py' or Path(data.__file__).resolve()!=src/'data_v2.py':
            raise ValueError("Resolved modules do not match --src")
        self.v,self.data=v,data
        self.site=load_site(args.site)
        self.device=torch.device('cuda',0)
        if not torch.cuda.is_available(): raise RuntimeError('Real K2/K3 requires CUDA')
        v.start()
        self.train,self.val=check_split(v.SPLIT)
        if list(v.VAL)!=self.val or list(data.SPLIT["train"])!=self.train:
            raise ValueError("Data loader and evaluator disagree on case order")
        if tuple(v.CFG.patch_size)!=(128,)*3 or not np.allclose(v.CFG.spacing,.8):
            raise ValueError("Wrong V configuration. Require 128^3 patches and 0.8 mm")

        ckpt=Path(v.read(v.V/'training_complete.json')['checkpoint'])
        core,meta=v.original()
        if meta.get('optimizer_steps')!=90000 or meta.get('group')!='VesMamba':
            raise ValueError("Wrong checkpoint")
        self.vsha=digest(ckpt)
        if self.vsha != v.read(args.f3)['source_sha256']:
            raise ValueError('V90k differs from F23')
        split_id=meta['split_sha256']
        del meta
        self.device_uuid=__import__("os").environ["CUDA_VISIBLE_DEVICES"]
        self.core=core.to(self.device).eval()
        deep=self.core.decoder.deep_supervision
        self.core.decoder.deep_supervision=False
        check=predictor(v,self.core)
        del check
        self.core.decoder.deep_supervision=deep
        self.source=v.DATA/v.CFG.data_identifier
        self.dataset=data.nnUNetDataset(str(self.source),self.train)
        files=[]
        for k in self.train:
            fps=[self.source/(k+ext) for ext in ('.npy','_seg.npy','.npz','.pkl')]
            if not any(p.is_file() for p in fps): raise FileNotFoundError('Training case missing')
            files.append([(a.name,a.stat().st_size,a.stat().st_mtime_ns) for a in fps if a.exists()])
        self.protocol_id=signature(dict(weights=self.vsha,split=split_id,order=v.SPLIT,
            train_metadata=files,plans=v.PLANS.plans,protocol="0.8-128-0.50-noTTA-FP16-2026",
            loader=digest(src/'data_v2.py'),validator=digest(src/'val_v2.py'),
            site=digest(args.site),version=torch.__version__,
            deterministic_inference=True, data_protocol='local_v1',
            cuda=torch.version.cuda,
            score_hashes={k:digest(sys.modules[k].__file__) for k in
                          ('surface1','evaluation.branch_metrics','evaluation.skeleton_metrics',
                           'evaluate_airrc',self.core.__class__.__module__)
                          if getattr(sys.modules.get(k),'__file__',None)}))


        self.fingerprint=signature((self.device_uuid,self.protocol_id))

        if self.arm=='K2':
            from .native_cache import resolve
            resolve(self,args)
            for name in self.val:
                img=self.images/(name+'_0000.nii.gz')
                if not img.is_file():
                    raise FileNotFoundError(img)

    def prepare(self):
        if self.arm=='K2':
            from . import native_cache,profile
            native_cache.prepare(self)
            profile.prepare(self)
        else:
            from .data import prepare
            prepare(self)

    def loader(self,block):
        from .data import Loader
        return Loader(self,block)

    @torch.no_grad()
    def validate(self,net,step,verify_zero=False):
        from .metrics import score_with_site
        v=self.v
        directory=self.root
        folder=directory/('validation_%05d'%step)
        directory.mkdir(parents=True,exist_ok=True)
        import time
        def measured(model,path,index,tag):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started=time.monotonic()
            if self.arm=='K2' and model is net:
                from .profile import post_native
                # Keep the anchor validator's sidecar files separate from the PA refinement.
                dest=fresh(path)
                dest.mkdir()
                v.validate(net.core.eval(),dest/'anchor',index)
                post_native(self,net,dest,index,source=dest/'anchor')
            else:
                v.validate(model.eval(),fresh(path),index)
            torch.cuda.synchronize()
            write(directory/f'infer_{tag}.json',dict(n=16,seconds=time.monotonic()-started,
                    peak_MiB=torch.cuda.max_memory_reserved()/2**20))
        def fresh(dst):
            # Incomplete evaluation may contain partial masks. Preserve it for debugging.
            if dst.exists():
                dst.rename(directory/(dst.name+'.partial.'+str(time.time_ns())))
            return dst
        state=torch.are_deterministic_algorithms_enabled()
        warning=torch.is_deterministic_algorithms_warn_only_enabled()
        prev=(net.core.decoder.deep_supervision,net.deep_supervision)
        try:
            net.eval()
            net.core.decoder.deep_supervision=False
            net.deep_supervision=False
            torch.use_deterministic_algorithms(True)
            if step==0:
                measured(net.core,folder,90000,'V90k')
                if not verify_zero: raise ValueError('Initial full-volume check required')
                measured(net,directory/'zero_student',0,'init')
            else:
                measured(net,folder,step,step)
        finally:
            torch.use_deterministic_algorithms(state,warn_only=warning)
            net.core.decoder.deep_supervision,net.deep_supervision=prev
        reader=v.PLANS.image_reader_writer_class()
        rows=[]
        ceiling=[]
        edits=[]
        branch_stats=[]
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
                    raise RuntimeError(f"Initial whole-case output differs from same-card V on V{i:02d}, check tiling and FP16")
                del zero
            scored=score_with_site(mask,gt,ref['spacing'],k,self.site)
            rows.append(dict(case=f'V{i:02d}',**scored))
            if not step and self.arm=='K2':
                from .regions import wall_ceiling
                info=wall_ceiling(gt.astype(bool,copy=False),mask.astype(bool,copy=False),
                                  ref['spacing'],self.site.skeleton_coordinates)
                ceiling.append(dict(case=f'V{i:02d}',**info))
            if step:
                # No old experiment is required here. Compare candidate and its own V replay only.
                from .regions import transitions
                base,props=load(directory/'validation_00000'/'masks')
                if base.shape!=mask.shape or props['sitk_stuff']!=ref['sitk_stuff']:
                    raise RuntimeError('Candidate and replay grids differ')
                local=transitions(gt.astype(bool,copy=False),base.astype(bool,copy=False),
                                  mask.astype(bool,copy=False),ref['spacing'])
                edits.extend(dict(case=f'V{i:02d}',step=step,**e) for e in local)
                graph=self.site._reference(k,gt.astype(bool,copy=False),np.asarray(ref['spacing']))
                _,before=self.site.branch_coverages(graph,base.astype(bool,copy=False))
                _,after=self.site.branch_coverages(graph,mask.astype(bool,copy=False))
                if [b['branch_id'] for b in before]!=[b['branch_id'] for b in after]:
                    raise ValueError('Branch order mismatch')
                pairs=[(a,b) for a,b in zip(before,after) if not a['exclusion_reason']]
                lost=[a for a,b in pairs if a['detected80'] and not b['detected80']]
                gained=[b for a,b in pairs if not a['detected80'] and b['detected80']]
                branch_stats.append(dict(case=f'V{i:02d}',step=step,n=len(pairs),lost=len(lost),gained=len(gained),
                    lost_from_80_to_90=sum(a['coverage']<.9 for a in lost),
                    lost_from_90_to_100=sum(a['coverage']>=.9 for a in lost)))
                del base
            print('SCORED',self.arm,step,i,flush=True)
            del mask,gt
        if len(rows)!=16:
            raise ValueError("Missing cases")
        if step==0:
            baseline=np.array([np.mean([r[key] for r in rows]) for key in ('dice','bdr80','hd95')])
            expected=[87.67271588015736,81.1700602821909,3.427141239758813]
            if np.any(np.abs(baseline-expected)>np.array([.01,.05,.01])):
                raise RuntimeError(f'Baseline mismatch {baseline}. Check the V weights, F23 scorer, grids and hardware.')
            write(self.root/'identity.json',dict(cases=len(rows),different_voxels=0,device=self.device_uuid,
                  teacher=self.vsha,deterministic=True))
        if ceiling:
            table(directory/'wall_ceiling.csv',ceiling)
        if edits:
            table(directory/f'edit_regions_{step:05d}.csv',edits)
            table(directory/f'branch_flips_{step:05d}.csv',branch_stats)
        gc.collect()
        return rows
