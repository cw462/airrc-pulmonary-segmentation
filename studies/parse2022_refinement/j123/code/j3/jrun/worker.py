"""Deterministic paired crops per training step, atomic resume, patient-level validation."""
import argparse, zipfile, csv, math, json, time, random
from pathlib import Path
import numpy as np
import torch
from .model import Study,ARMS,optimizer_for,set_lr
from .common import digest,signature,atomic,table,read,write,schedule
from .loss import refine_loss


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


def tensors(project,batch):
    if len(batch['keys'])!=2 or not set(batch['keys']).issubset(project.train):
        raise RuntimeError("Only paired train batches are allowed")
    x=batch['data'].to(project.device)
    labels=batch['target']
    y=(labels[0] if isinstance(labels,(list,tuple)) else labels).to(project.device)
    if x.shape!=y.shape or x.shape[:2]!=(2,1) or (not project.demo and x.shape[2:]!=(128,128,128)):
        raise RuntimeError("Expected matching native CT and binary labels [2,1,128,128,128]")
    if not torch.isfinite(x).all(): raise ValueError('Nonfinite training image')
    return x,y,batch['ordered']


@torch.no_grad()
def verify(net,project,batch):
    x,_,_=tensors(project,batch)
    net.eval()
    net.deep_supervision=True
    net.core.decoder.deep_supervision=True
    with torch.autocast(project.device.type,enabled=not project.demo):
        original=net.core(x)
        candidate,aux=net(x,return_aux=True)
        if not isinstance(original,(list,tuple)) or len(original)!=5 or len(candidate)!=5:
            raise RuntimeError('Expected five output scales from the V90k core')
        for a,b in zip(original,candidate):
            torch.testing.assert_close(a.float(),b.float(),atol=1.e-5,rtol=0)
        if net.arm=='J3':
            from .backbone import probe_backbone
            write(project.root/'backbone_probe.json',probe_backbone(net,x[:1]))
    net.core.decoder.deep_supervision=False
    net.train()


def step_once(net,project,opt,scaler,batch,k):
    x,y,meta=tensors(project,batch)
    if batch.get("step",k)!=k: raise ValueError("Out-of-order patch")
    set_lr(opt,k)
    for attempt in range(8):
        opt.zero_grad(set_to_none=True)
        watch=net.arm=='J3' and (k<2 or (k+1)%500==0)
        samples={}
        handles=[]
        if watch:
            def meter(i):
                def measure(_layer,inputs,output):
                    with torch.no_grad():
                        a=inputs[0].detach().float()
                        d=output.detach().float()-a
                        samples[str(i)]=dict(rms_relative=float((d.square().mean()/
                              a.square().mean().clamp_min(1.e-12)).sqrt()),
                              touched_fraction=float((d!=0).float().mean()))
                return measure
            handles=[layer.register_forward_hook(meter(i)) for i,layer in enumerate(net.recurrent_layers(),2)]
        try:
            with torch.autocast(project.device.type,enabled=not project.demo):
                outputs,aux=net(x,return_aux=True)
        finally:
            for handle in handles: handle.remove()
        base,guard,detail=refine_loss(outputs,aux,y,meta,k)
        loss=base+guard
        del outputs,aux
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        main=[p for group in opt.param_groups for p in group['params']]
        norms=[torch.nn.utils.clip_grad_norm_(main,12.,foreach=False)]
        old=scaler.get_scale()
        if not all(torch.isfinite(n) for n in norms):
            if not scaler.is_enabled():
                raise FloatingPointError("Gradient overflow in FP32")
            scaler.update(new_scale=old*.5)
            continue
        if k<2:
            if any(p.grad is not None or p.requires_grad for p in net.core.parameters()):
                raise AssertionError("Frozen V drifted")
            if any(not any(p.grad is not None and p.grad.abs().max()>0 for p in g['params'])
                   for g in opt.param_groups):
                raise RuntimeError("Missing gradient in a trainable group")
            detail_grad={g['name']:max(float(p.grad.detach().abs().amax()) for p in g['params']
                                           if p.grad is not None) for g in opt.param_groups}
            for idx,layer in enumerate(net.recurrent_layers(),2):
                # Zero write gives an exactly silent branch at initialization.
                # The encoder projection can receive gradients from update 2.
                for name,p in [('write',layer.write.weight),('encode',layer.encode.weight)]:
                    g=0. if p.grad is None else float(p.grad.detach().abs().max())
                    detail_grad['stage%d_%s'%(idx,name)]=g
                    if (name=='write' or k==1) and not g>0.:
                        raise RuntimeError('No gradient through J3 stage %d %s'%(idx,name))
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale()<old:
            continue
        if k<2:
            write(project.root/('gradients_%05d.json'%(k+1)),detail_grad)
        if watch:
            if set(samples)!={'2','3'}: raise RuntimeError('Missing stage readings')
            write(project.root/('ssm_before_%05d.json'%(k+1)),samples)
        return dict(base=float(base.detach()),guard=float(guard.detach()),
                    main_grad=float(norms[0]),amp_retries=attempt,
                    **{name:float(value) for name,value in detail.items()})
    raise FloatingPointError("Cannot make a finite AMP update after 8 attempts")


def run(args):
    arm=args.arm
    seed()
    torch.set_num_threads(2)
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
                augmentation='paired_flip_gain_v1',teacher_sha256=proj.vsha,source=proj.fingerprint,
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
          inference=sum(p.numel() for p in net.student.parameters()),
          added_ssm=sum(p.numel() for u in net.recurrent_layers() for p in u.parameters())))
    opt=optimizer_for(net)
    scaler=torch.amp.GradScaler('cuda',enabled=cuda) if hasattr(torch.amp,'GradScaler') else torch.cuda.amp.GradScaler(enabled=cuda)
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
            net.deep_supervision=True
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
    if not begin:
        evaluate(0)
    else:
        table(folder/'training.csv',history)
        evaluate(begin)   # finish interrupted validation before any new update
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
        if arm=='J3':
            for i,unit in enumerate(net.recurrent_layers(),2):
                row['stage%d_write_norm'%i]=float(unit.write.weight.detach().norm())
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
            from .report import generate
            generate(folder,demo=proj.demo)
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
            for path in sorted(folder.glob('ssm_before_*.json')):
                z.write(path,path.name)
            for file in ('params.json','gradients_00001.json','gradients_00002.json','backbone_probe.json'):
                if (folder/file).exists(): z.write(folder/file,file)
            if not demo:
                for item in ('branch_summary.csv','regions.csv'):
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
    """Use the same V90k after strict loading. Move the returned model to the desired device."""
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
    p.add_argument('--demo',action='store_true')
    p.add_argument('--arm',required=True,choices=ARMS)
    args=p.parse_args()
    if not args.demo and not (args.src and args.site and args.f3):
        p.error('Use the supervisor run.py with --src')
    run(args)
