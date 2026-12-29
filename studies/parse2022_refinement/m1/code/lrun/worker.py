"""Step-indexed training draws, atomic resume, patient-level validation."""
import argparse, zipfile, csv, math, json, time, random
from pathlib import Path
import numpy as np
import torch
from .model import Study,ARMS,optimizer_for,set_lr
from .common import digest,signature,atomic,table,read,write,schedule



def save_torch(path, obj):
    with atomic(path,binary=True) as handle:
        torch.save(obj,handle)


def seed():
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)


def rng_state(cuda):
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if cuda else None,
                python=random.getstate(),numpy=np.random.get_state())


def restore_rng(s):
    torch.set_rng_state(s['cpu'])
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    if s['cuda'] is not None:
        torch.cuda.set_rng_state(s['cuda'])


def checked_batch(net,project,batch):
    if len(batch['keys'])!=2 or not set(batch['keys']).issubset(project.train):
        raise ValueError('Require two train-only draws')
    pts,valid=np.asarray(batch['points']),np.asarray(batch['valid'])
    if (len(batch['graphs'])!=2 or batch['node'].shape!=valid.shape or
        batch['weights'].shape!=valid.shape or not np.isfinite(batch['weights']).all()
        or ((batch['weights']>0)!=valid).any()):
        raise ValueError('M1 weights or graphs missing')
    for g,ids in zip(batch['graphs'],batch['node']):
        if not (len(g['mass']) and g['labels'].shape==(len(g['mass']),4)
                and g['mass'].min()>0 and ids.min()>=0 and ids.max()<len(g['mass'])):
            raise ValueError('Bad graph or sampled node')
    x,xyz=np.asarray(batch['data']),np.asarray(batch['xyz'])
    if x.shape[:2]!=(2,1) or x.ndim!=5 or (not project.demo and x.shape[2:]!=(128,)*3):
        raise ValueError('Expected [2,1,128,128,128]')
    if (valid.ndim!=2 or valid.shape[0]!=2 or pts.shape!=valid.shape+(58,)
            or xyz.shape!=valid.shape+(3,) or valid.dtype!=np.bool_):
        raise ValueError('Invalid sparse training batch')
    if not all(np.isfinite(item).all() for item in (x,pts,xyz)):
        raise ValueError('Non-finite image, coordinate or native point')
    bits=pts[valid][:,48:54]
    if not np.all(pts[valid][:,55]*(2.*bits[:,0]-1.)>0):
        raise ValueError('V distance sign mismatch')
    if not len(bits):
        raise ValueError('No native candidates in either patch. Inspect registration and training masks.')
    if (not np.isin(bits,[0.,1.]).all() or np.any(bits[:,1]>bits[:,0]) or
            np.any(bits[:,3]>bits[:,2]) or np.any(bits[:,4]*bits[:,2]) or
            np.any(xyz[valid]<-.5) or np.any(xyz[valid]>np.array(x.shape[2:])-.5)):
        raise ValueError('Invalid native coordinates, target, predicted or reference skeleton')


@torch.no_grad()
def verify(net,project,batch):
    from . import m1
    tensor=torch.as_tensor
    checked_batch(net,project,batch)
    net.eval()
    with torch.autocast(project.device.type,enabled=not project.demo):
        x=tensor(batch['data'],device=project.device).float()
        target=net.core(x)
        dense=net(x)
        pred,_=m1.forward_points(net,dense,batch)
        if not torch.equal(target,dense[:,:2]) or not (pred['raw'][tensor(batch['valid'],device=project.device)]<0).all():
            raise RuntimeError('Initial dense anchor or initial edit identity failed')
    net.train()


def step_once(net,project,opt,scaler,batch,k):
    from .m1 import objective
    if batch.get('step',k)!=k:
        raise ValueError('Out-of-order training batch')
    checked_batch(net,project,batch)

    set_lr(opt,k)
    for attempt in range(10):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(project.device.type,enabled=not project.demo):
            base,guard,detail=objective(net,batch,project.device)
        loss=base+guard
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        params=list(net.branch.parameters())
        norm=torch.nn.utils.clip_grad_norm_(params,5.,foreach=False)
        old=scaler.get_scale()
        if not torch.isfinite(norm):
            if not scaler.is_enabled():
                raise FloatingPointError('Gradient overflow in FP32')
            scaler.update(new_scale=old*.5)
            continue
        if k<2:
            if any(p.grad is not None or p.requires_grad for p in net.core.parameters()):
                raise RuntimeError('V gradients or trainable encoder')
            grads={n:float(p.grad.abs().max()) if p.grad is not None else 0.
                   for n,p in net.branch.named_parameters()}
            need=['offset.weight','fuse.0.weight','context.out.4.weight','pathway.score.weight','joint.weight']
            if not any(grads[name+'.2.weight']>0 for name in ('wall','drop','extend')):
                raise RuntimeError('No expert received a gradient')
            for name in need:
                if not grads[name]>0:
                    raise RuntimeError('No '+net.arm+' gradient for '+name)
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale()<old:
            continue
        if k<2:
            write(project.root/('gradients_%05d.json'%(k+1)),grads)
        return dict(base=float(base.detach()),guard=float(guard.detach()),
                    main_grad=float(norm),amp_retries=attempt,
                    **{name:float(value) for name,value in detail.items()})
    raise FloatingPointError('Could not obtain a finite AMP update')


def run(args):
    arm=args.arm
    seed()
    torch.set_num_threads(1 if args.demo else 2)
    if args.demo:
        from .demo import Project
    else:
        from .project import Project
    proj=Project(args)
    cuda=not proj.demo
    dev=proj.device
    root=Path(args.out)
    folder=root
    folder.mkdir(parents=True,exist_ok=True)
    final=2 if proj.demo else 10000
    block=1 if proj.demo else 500
    config=dict(arm=arm,seed=2026,batch=2,local_mm=.8,step_fraction=.5,
                augmentation='paired_flip_gain_v1', input_id=getattr(proj,'input_id',None),
                native_source=getattr(proj,'source_id',None),teacher_sha256=proj.vsha,source=proj.fingerprint,
                demo=proj.demo,final=final,protocol_id=getattr(proj,"protocol_id",proj.fingerprint),
                code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')
                      if p.stem not in ['report','demo']})
    tag=signature(config)
    manifest=folder/'config.json'
    if manifest.exists():
        if json.loads(read(manifest))['signature']!=tag:
            raise RuntimeError("Data, protocol or code changed. Use a fresh output directory.")
    elif any(folder.iterdir()):
        raise RuntimeError("Refuse to reuse an unmanaged directory")
    write(manifest,dict(**config,signature=tag,gpu_uuid=getattr(proj,'device_uuid',''),device=torch.cuda.get_device_name() if cuda else 'DEMO CPU'))
    if (folder/'complete.json').exists():
        finish(folder,proj.demo,proj.vsha,tag,arm)
        print(arm,'already complete')
        return
    net=Study(proj.core,arm).to(dev)
    write(folder/'params.json',dict(trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
          inference=sum(p.numel() for p in net.parameters()),
          frozen=sum(p.numel() for p in net.core.parameters())))
    opt=optimizer_for(net)
    amp=cuda
    scaler=torch.amp.GradScaler('cuda',enabled=amp) if hasattr(torch.amp,'GradScaler') else torch.cuda.amp.GradScaler(enabled=amp)
    history=[]
    begin=0
    latest=folder/'latest.pt'
    print(arm, 'trainable by group', [sum(p.numel() for p in g['params']) for g in opt.param_groups],
          'peak LR',[g['peak_lr'] for g in opt.param_groups],flush=True)

    def weights(step):
        return dict(signature=tag,arm=arm,step=step,teacher_sha256=proj.vsha,
                    student=net.compact())

    def evaluate(step):
        if step and step not in schedule(proj.demo):
            return
        preserve=rng_state(cuda)
        try:
            net.eval()
            if cuda:
                torch.cuda.empty_cache()
            path=folder/('val_%05d.csv'%step)
            if path.is_file():
                return
            t=time.monotonic()
            rows=proj.validate(net,step,verify_zero=(step==0))
            if len(rows)!=16 or [r['case'] for r in rows]!=[f'V{i:02d}' for i in range(1,17)]:
                raise RuntimeError("Missing or reordered val16 patients")
            avg={k:math.fsum(r[k] for r in rows)/16 for k in ('dice','bdr80','hd95')}
            write(folder/('timing_%05d.json'%step),dict(step=step,seconds=time.monotonic()-t,**avg))
            table(path,rows)
            print("SYNTHETIC" if proj.demo else "VAL16",arm,step,avg,flush=True)
        finally:
            net.deep_supervision=False
            net.train()
            restore_rng(preserve)

    if latest.exists():
        # Only reload this runner's trusted local state. Never load third-party .pt files here.
        state=torch.load(latest,map_location='cpu',weights_only=False)
        if state['signature']!=tag:
            raise RuntimeError("Resume identity mismatch")
        net.restore(state['student'])
        opt.load_state_dict(state['opt'])
        scaler.load_state_dict(state['amp'])
        history,begin=state['history'],state['step']
        if begin%block or len(history)*block!=begin:
            raise RuntimeError('Checkpoint was not saved on a complete block')
        resumed_rng=state['rng']
        del state
    else:
        seed()
        resumed_rng=rng_state(cuda)
    def refresh(s):
        from .report import generate
        generate(folder,demo=proj.demo)
        if not proj.demo:
            from .snapshot import stage
            stage(folder,s)
    if not begin:
        evaluate(0)
    else:
        table(folder/'training.csv',history)
        evaluate(begin)   # finish interrupted validation before any new update
        if begin in schedule(proj.demo):
            refresh(begin)
    if not proj.demo and begin<final:
        identity=json.loads(read(folder/'identity.json'))
        if identity["cases"]!=16 or identity['different_voxels']!=0 or identity['teacher']!=proj.vsha:
            raise RuntimeError("No matching val16 identity check")
        proj.prepare()
    net.core.decoder.deep_supervision=False
    restore_rng(resumed_rng)
    for b in range(begin//block,final//block):
        net.train()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t=time.monotonic()
        loader=proj.loader(b)
        logs=[]
        try:
            for k in range(b*block,(b+1)*block):
                batch=next(loader)
                if not k:
                    rng=rng_state(cuda)
                    verify(net,proj,batch)
                    restore_rng(rng)
                stats=step_once(net,proj,opt,scaler,batch,k)
                if k==0 and cuda:
                    free,total=torch.cuda.mem_get_info()
                    write(folder/'first_update.json',dict(peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                          peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                          free_MiB=free/2**20,total_MiB=total/2**20,**stats))
                logs.append(stats)
                del batch
                if k==0 or (k+1)%25==0:
                    write(folder/'status.json',dict(step=k+1,arm=arm,**stats))
                    print('STEP',arm,k+1,round(stats['base'],6),flush=True)
        finally:
            loader._finish()
            del loader
        opt.zero_grad(set_to_none=True)
        step=(b+1)*block
        row=dict(step=step,seconds=time.monotonic()-t,
                 peak_MiB=round(torch.cuda.max_memory_reserved()/2**20) if cuda else 0,
                 **{'lr_'+g['name']:g['lr'] for g in opt.param_groups})
        for k in logs[0]:
            total=sum(o[k] for o in logs)
            row[k]=total if k=='amp_retries' else total/block
        history.append(row)
        if step in schedule(proj.demo):
            save_torch(folder/('student_%05d.pt'%step),weights(step))
        save_torch(latest,dict(**weights(step),opt=opt.state_dict(),amp=scaler.state_dict(),
                               history=history,rng=rng_state(cuda)))
        table(folder/'training.csv',history)
        evaluate(step)
        if step in schedule(proj.demo):
            refresh(step)
        if proj.demo and getattr(args,"interrupt",False) and step==1:
            raise InterruptedError("Requested test of recovery")
    finish(folder,proj.demo,proj.vsha,tag,arm)
    write(folder/'complete.json',dict(final=final,signature=tag,demo=proj.demo))
    print('COMPLETE',arm,flush=True)


def finish(folder,demo,vsha,tag,arm):
    from .report import generate
    report=generate(folder,demo=demo)
    with (report.parent/'selection.csv').open(encoding='utf-8-sig',newline='') as f:
        selected=next(csv.DictReader(f))
    if not selected['selected_step']:
        raise RuntimeError("Expected all validation rounds before completion")
    k=int(selected['selected_step'])
    target=folder/('student_%05d.pt'%k)
    if not target.is_file():
        raise FileNotFoundError(target)
    write(folder/'selected.json',dict(arm=arm,signature=tag,step=k,weights=target.name,
        teacher_sha256=vsha,status=selected['status'],demo=demo))
    out=folder/('SYNTHETIC_ONLY.zip' if demo else f'PARSE2022_{arm}_results.zip')
    with atomic(out,binary=True) as f:
        with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for file in ('REPORT.md','selection.csv','validation.csv','paired.csv',
                         'case_deltas.csv','direction_groups.csv'):
                z.write(report.parent/file,file)
            z.write(folder/'training.csv','training.csv')
            for path in sorted(folder.glob('actions_*.csv')):
                z.write(path,path.name)
            if (folder/'teacher_cost.json').exists():
                cost=json.loads(read(folder/'teacher_cost.json'))
                z.writestr('teacher_cost.json',json.dumps({k:cost[k] for k in ('seconds','n','provenance')}))
            for file in ('params.json','gradients_00001.json','gradients_00002.json'):
                if (folder/file).exists(): z.write(folder/file,file)
            if not demo:
                z.write(folder/'experts.csv','experts.csv')
                for s in schedule(False):
                    z.write(folder/f'experts_{s:05d}.csv',f'experts_{s:05d}.csv')
                for item in ('branch_summary.csv','regions.csv','action_summary.csv'):
                    z.write(report.parent/item,item)
            if not demo:
                for stamp in [*folder.glob('cache_timing_*.json'),*folder.glob('infer_*.json')]:
                    z.write(stamp,stamp.name)
                for i in schedule(demo):
                    name='edit_regions_%05d.csv'%i
                    z.write(folder/name,name)
                    name='branch_flips_%05d.csv'%i
                    z.write(folder/name,name)
            for i in (0,*schedule(demo)):
                name='timing_%05d.json'%i
                z.write(folder/name,name)
    print('Local report',report,'metrics',out,flush=True)


def restore_selected(original_core,folder,teacher_sha256):
    """Move to device after loading. Use inference.predict_case for image-level prediction."""
    folder=Path(folder)
    record=json.loads(read(folder/'selected.json'))
    if record['arm'] not in ARMS or record['teacher_sha256']!=teacher_sha256:
        raise ValueError('Wrong teacher identity')
    state=torch.load(folder/f"student_{record['step']:05d}.pt",map_location='cpu',weights_only=True)
    if (state['signature']!=record['signature'] or state['teacher_sha256']!=teacher_sha256 or
            state['arm']!=record['arm'] or state['step']!=record['step']):
        raise ValueError('Checkpoint does not match selected record')
    net=Study(original_core,record['arm'])
    net.restore(state['student'])
    net.deep_supervision=False
    return net.eval()


if __name__=='__main__':
    import multiprocessing as mp
    mp.set_start_method("spawn",force=True)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--src',type=Path)
    p.add_argument('--site',type=Path)
    p.add_argument('--f3',type=Path)
    for arg in ('--v-cache','--raw','--images'):
        p.add_argument(arg,type=Path)
    p.add_argument('--demo',action='store_true')
    p.add_argument('--arm',required=True,choices=ARMS)
    args=p.parse_args()
    if not args.demo and not (args.src and args.site and args.f3):
        p.error('Use the supervisor run.py with --src')
    run(args)
