"""One deterministic per-block loader per worker, atomic resume, patient-level validation."""
import csv, gc, math, os, json, time, random
from pathlib import Path
import numpy as np
import torch
from .model import Variant,optimizer_for,set_lr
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
    return x,y,batch['ordered']


@torch.no_grad()
def verify(net,project,batch):
    x,_,_=tensors(project,batch)
    net.eval()
    net.deep_supervision=True
    with torch.autocast(project.device.type,enabled=not project.demo):
        original=net.core(x)
        candidate,aux=net(x,return_aux=True)
        if not isinstance(original,(list,tuple)) or len(original)!=5 or len(candidate)!=5:
            raise RuntimeError('Expected five output scales from the V90k core')
        for a,b in zip(original,candidate):
            torch.testing.assert_close(a.float(),b.float(),atol=1.e-5,rtol=0)
        torch.testing.assert_close(aux["teacher"],original[0][:,1:2].float()-original[0][:,:1].float())
        if net.direction is not None:
            net.use_direction=True
            try:
                torch.testing.assert_close(net(x)[0].float(),original[0].float(),atol=1.e-5,rtol=0)
            finally:
                net.use_direction=False
    net.train()


def step_once(net,project,opt,scaler,batch,k):
    x,y,meta=tensors(project,batch)
    set_lr(opt,k)
    if net.arm=="G1":
        if int(batch["hard_index"])!=k or abs(int(batch["hard_code"]))!=1+k%2:
            raise RuntimeError("Original ordered augmenter expected. Check worker assignment.")
    for attempt in range(8):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(project.device.type,enabled=not project.demo):
            outputs,aux=net(x,return_aux=True)
        base,guard=refine_loss(outputs,aux,y,meta,k,net.arm)
        side=base.new_zeros(())
        if net.direction is not None:
            # Avoid learning the artificial FP/FN prior introduced by the hard sampler.
            from .direction import direction_loss
            i=1-int(batch['hard_slot'])
            valid=torch.as_tensor(np.asarray(meta[i][3]),device=x.device,dtype=torch.bool)[None,None]
            side=direction_loss(aux['scores'][i:i+1].float(),aux['teacher'][i:i+1],y[i:i+1],valid)
        loss=base+guard+.02*side
        monitor=aux['stats'].detach()
        del outputs,aux
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        # The direction head is a separate graph and gets independent clipping.
        main=[p for group in opt.param_groups[:2] for p in group['params']]
        norms=[torch.nn.utils.clip_grad_norm_(main,12.,foreach=False)]
        if net.direction is not None:
            norms.append(torch.nn.utils.clip_grad_norm_(net.direction.parameters(),12.,foreach=False))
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
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale()<old:
            continue
        row=dict(base=float(base.detach()),guard=float(guard.detach()),
                 direction_loss=float(side.detach()),main_grad=float(norms[0]),
                 amp_retries=attempt,fp=int(batch.get('hard_code',0)==1),
                 fn=int(batch.get('hard_code',0)==2),fallback=int(batch.get('hard_code',0)<0))
        if net.arm=='F2plus':
            for i,(offset,sat) in enumerate(monitor.cpu().tolist()):
                row['offset'+str(i)]=offset
                row['saturated'+str(i)]=sat
        return row
    raise FloatingPointError("Cannot make a finite AMP update after 8 attempts")


def run(args,arm):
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
    folder=root/arm
    folder.mkdir(parents=True,exist_ok=True)
    side=arm=="G1" and not args.no_direction
    final=2 if proj.demo else 10000
    block=1 if proj.demo else 500
    config=dict(arm=arm,seed=2026,teacher_sha256=proj.vsha,source=proj.fingerprint,
                direction=side,demo=proj.demo,final=final,
                code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')
                      if p.stem not in ['report','demo']})
    tag=signature(config)
    manifest=folder/'config.json'
    if manifest.exists():
        if json.loads(read(manifest))['signature']!=tag:
            raise RuntimeError("Data, protocol or code changed. Use a fresh output directory.")
    elif any(folder.iterdir()):
        raise RuntimeError("Refuse to reuse an unmanaged directory")
    write(manifest,dict(**config,signature=tag,device=torch.cuda.get_device_name() if cuda else 'DEMO CPU'))
    if (folder/'complete.json').exists():
        print(arm,'already complete')
        return
    net=Variant(proj.core,arm,direction=side).to(dev)
    opt=optimizer_for(net)
    scaler=torch.amp.GradScaler('cuda',enabled=cuda)
    history=[]
    begin=0
    latest=folder/'latest.pt'
    print(arm, 'trainable by group', [sum(p.numel() for p in g['params']) for g in opt.param_groups],
          'peak LR',[g['peak_lr'] for g in opt.param_groups],flush=True)

    def weights(step):
        return dict(signature=tag,arm=arm,step=step,teacher_sha256=proj.vsha,
                    direction=side,student=net.compact())

    def evaluate(step):
        if step and step not in schedule(arm,proj.demo):
            return
        preserve=rng_state(cuda)
        try:
            names=[arm]+(['G1D'] if step and side else [])
            net.eval()
            if cuda:
                torch.cuda.empty_cache()
            for name in names:
                sub=root/name
                sub.mkdir(exist_ok=True,parents=True)
                path=sub/('val_%05d.csv'%step)
                if path.is_file():
                    continue
                net.use_direction=name=='G1D'
                t=time.monotonic()
                rows=proj.validate(net,name,step,verify_zero=(step==0))
                if len(rows)!=16 or [r['case'] for r in rows]!=[f'V{i:02d}' for i in range(1,17)]:
                    raise RuntimeError("Missing or reordered val16 patients")
                avg={k:math.fsum(r[k] for r in rows)/16 for k in ('dice','bdr80','hd95')}
                write(sub/('timing_%05d.json'%step),dict(step=step,seconds=time.monotonic()-t,**avg))
                table(path,rows)
                print("SYNTHETIC" if proj.demo else "VAL16",name,step,avg,flush=True)
        finally:
            net.use_direction=False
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
    if begin<final:
        proj.prepare(arm)
    restore_rng(resumed_rng)
    for b in range(begin//block,final//block):
        net.train()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t=time.monotonic()
        loader=proj.loader(arm,b)
        logs=[]
        try:
            for k in range(b*block,(b+1)*block):
                batch=next(loader)
                if not k:
                    rng=rng_state(cuda)
                    verify(net,proj,batch)
                    restore_rng(rng)
                stats=step_once(net,proj,opt,scaler,batch,k)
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
                 lr_first=opt.param_groups[0]['lr'],lr_last=opt.param_groups[1]['lr'])
        for k in logs[0]:
            total=sum(o[k] for o in logs)
            row[k]=total if k in ['fp','fn','fallback','amp_retries'] else total/block
        history.append(row)
        if step in schedule(arm,proj.demo):
            save_torch(folder/('student_%05d.pt'%step),weights(step))
        save_torch(latest,dict(**weights(step),opt=opt.state_dict(),amp=scaler.state_dict(),
                               history=history,rng=rng_state(cuda)))
        table(folder/'training.csv',history)
        evaluate(step)
        if proj.demo and getattr(args,"interrupt",False) and step==1:
            raise InterruptedError("Requested test of recovery")
    for name in ([arm,'G1D'] if side else [arm]):
        common=schedule('G1',proj.demo)
        candidate={}
        for k in schedule(name,proj.demo):
            with (root/name/('val_%05d.csv'%k)).open(encoding='utf-8') as handle:
                rows=list(csv.DictReader(handle))
            if len(rows)!=16:
                raise RuntimeError('Incomplete validation')
            if k in common:
                candidate[k]=math.fsum(float(r['dice']) for r in rows)/16
        best=max(common,key=lambda k:candidate[k])
        write(root/name/'selected.json',dict(arm=name,step=best,dice=candidate[best],
            source_arm=arm,weights=f'{arm}/student_{best:05d}.pt',
            use_direction=name=='G1D',teacher_sha256=proj.vsha))
    write(folder/'complete.json',dict(final=final,signature=tag,demo=proj.demo))
    print('COMPLETE',arm,flush=True)


def restore_selected(original_core, root, name,teacher_sha256):
    """Attach the selected learner to the same strictly-loaded original V90k."""
    root=Path(root)
    record=json.loads(read(root/name/'selected.json'))
    arm='G1' if name=='G1D' else name
    if name not in ('F2plus','G1','G1D') or record['arm']!=name:
        raise ValueError("Invalid selected model")
    state=torch.load(root/arm/f"student_{record['step']:05d}.pt",map_location='cpu',weights_only=True)
    if state['arm']!=arm or state['teacher_sha256']!=teacher_sha256 or state['step']!=record['step']:
        raise ValueError("Wrong V checkpoint, step or architecture")
    net=Variant(original_core,arm,direction=state['direction'])
    net.restore(state['student'])
    net.use_direction=name=='G1D'
    net.deep_supervision=False
    return net.eval()
