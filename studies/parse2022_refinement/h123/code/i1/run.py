#!/usr/bin/env python3
"""Linux/WSL launcher. Independent I1 and optional CPU-only H audit. Never launches H training."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from i1run.common import write

BASE=Path(__file__).resolve().parent


def query(spec):
    out=subprocess.check_output(['nvidia-smi','--query-'+spec,'--format=csv,noheader,nounits'],
                                timeout=30,text=True)
    return [[v.strip() for v in row] for row in csv.reader(out.splitlines()) if row]


def candidates(spec,blocked):
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    allowed=None if visible is None else set(s.strip() for s in visible.split(','))
    busy={r[0] for r in query('compute-apps=gpu_uuid')}
    available=[]
    for idx,uuid,total,free,usage in query('gpu=index,uuid,memory.total,memory.free,utilization.gpu'):
        if allowed is not None and not {idx,uuid} & allowed:
            continue
        if {idx,uuid} & set(blocked) or uuid in busy or not uuid.startswith('GPU-'):
            continue
        if spec!='auto' and spec not in (idx,uuid):
            continue
        try:
            if float(free)>.90*float(total) and float(usage)<10:
                available.append((float(free),uuid))
        except ValueError:
            continue
    return [u for _,u in sorted(available,reverse=True)]


def reserve(spec,blocked):
    for uuid in candidates(spec,blocked):
        # The inherited advisory lock prevents two I1 workers from racing before CUDA startup.
        path='/tmp/parse22-I1-'+uuid+'.lock'
        fd=os.open(path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if uuid in candidates(spec,blocked):
                return uuid,fd
        except BlockingIOError:
            pass
        os.close(fd)
    raise RuntimeError('No idle, visible, unreserved GPU. H2/H3 were not touched.')


def env_for(uuid,src):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONHASHSEED='2026',PYTHONDONTWRITEBYTECODE='1',
             CUBLAS_WORKSPACE_CONFIG=':4096:8',nnUNet_compile='false')
    dirs=[str(BASE)]+([str(src)] if src else [])
    dirs.extend(str(Path(s).resolve()) for s in env.get('PYTHONPATH','').split(os.pathsep) if s)
    env['PYTHONPATH']=os.pathsep.join(dict.fromkeys(dirs))
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
                'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
        env[key]='1'
    if uuid and 'PYTORCH_ALLOC_CONF' not in env:
        env.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    return env


def supervise(args,lock):
    demo=args.mode=='smoke'
    root=args.out
    manifest=root/'i1_job.json'
    identity=dict(study='I1-v1',demo=demo,src=str(args.src),f3=str(args.f3))
    if manifest.exists():
        if json.loads(manifest.read_text())!=identity:
            raise ValueError('Different job or source. Choose a new output folder.')
    elif any(root.iterdir()):
        raise ValueError('Use a dedicated empty directory. Refusing to modify other studies.')
    else:
        write(manifest,identity)
    states={}
    active={}
    gpu_lock=None
    def record(label,state,**kwargs):
        states[label]=dict(state=state,utc=datetime.now(timezone.utc).isoformat(),**kwargs)
        write(root/'tasks.json',states)
        print(label,state,kwargs,flush=True)

    def start(label):
        nonlocal gpu_lock
        gpu=''
        if label=='audit':
            target=root/'audit'/str(time.time_ns())
            cmd=[str(BASE/'PARSE2022_H_Audit.py'),'--old',str(args.old),'--h1',str(args.h1),
                 '--src',str(args.src),'--h1-code',str(BASE),'--out',str(target)]
            for name in ('h2','h3'):
                if getattr(args,name) is not None:
                    cmd.extend(['--'+name,str(getattr(args,name))])
            report=target/'REPORT.md'
            locks=(lock,)
        else:
            target=root/'I1'
            report=target/'report'/'REPORT.md'
            cmd=['-m','i1run.worker','--out',str(target)]
            locks=(lock,)
            if demo:
                cmd+=['--demo']
            else:
                for p in [args.src/'data_v2.py',args.src/'val_v2.py',args.f3,BASE/'site_local.py']:
                    if not p.is_file():
                        raise FileNotFoundError(p)
                uuid=args.gpu
                prior=target/'config.json'
                if prior.is_file():
                    prior_uuid=json.loads(prior.read_text()).get('gpu_uuid')
                    if prior_uuid:
                        if uuid!='auto' and prior_uuid not in candidates(uuid,args.exclude_gpu):
                            raise RuntimeError('Resume requires same idle GPU UUID as the archived baseline')
                        uuid=prior_uuid
                gpu,gpu_lock=reserve(uuid,args.exclude_gpu)
                locks=(lock,gpu_lock)
                cmd+=['--src',str(args.src),'--site',str(BASE/'site_local.py'),'--f3',str(args.f3)]
        log=root/(label+'.log')
        with log.open('ab') as stream:
            stream.write(('\n--- '+datetime.now(timezone.utc).isoformat()+' ---\n').encode())
            stream.flush()
            proc=subprocess.Popen([sys.executable,'-u',*cmd],cwd=BASE,env=env_for(gpu,args.src),
                          stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=locks)
        active[label]=(proc,report)
        record(label,'running',pid=proc.pid,device=gpu or 'CPU',log=log.name)

    try:
        jobs=(['audit'] if args.old else [])+([] if args.audit_only else ['I1'])
        for label in jobs:
            try:
                start(label)
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                record(label,'failed',error=str(exc))
        while active:
            for label,(proc,report) in list(active.items()):
                rc=proc.poll()
                if rc is None:
                    continue
                del active[label]
                if label=='I1' and gpu_lock is not None:
                    os.close(gpu_lock)
                    gpu_lock=None
                if rc or not report.is_file():
                    record(label,'failed',returncode=rc,log=label+'.log')
                else:
                    record(label,'complete',report=str(report.relative_to(root)))
            if active:
                time.sleep(1)
    finally:
        for label,(proc,_) in active.items():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:
                    pass
            record(label,'interrupted',log=label+'.log')
        if gpu_lock is not None:
            os.close(gpu_lock)
    failed=[k for k,v in states.items() if v['state']=='failed']
    if failed:
        raise SystemExit('Failed: '+', '.join(failed)+'. Check '+str(root/'tasks.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('run','smoke'))
    for key in ('src','f3','old','h1','h2','h3'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',default='auto',help='auto or one physical GPU index / complete UUID')
    p.add_argument('--exclude-gpu',action='append',default=[],help='repeat per reserved device, e.g. H2/H3')
    p.add_argument('--audit-only',action='store_true')
    a=p.parse_args()
    if a.mode=='run' and not a.src:
        p.error('run requires --src')
    if a.mode=='smoke' and (a.src or a.f3 or a.audit_only or a.old or a.h1 or a.h2 or a.h3):
        p.error('Use smoke --out NEW_FOLDER without any real data')
    if bool(a.old)!=bool(a.h1) or ((a.h2 or a.h3 or a.audit_only) and not a.old):
        p.error('Optional CPU audit needs --old and --h1 together')
    if a.src and not a.f3:
        a.f3=a.src/'f23_20261226/results/F3/config.json'
    for key in ('src','out','f3','old','h1','h2','h3'):
        if getattr(a,key):
            setattr(a,key,getattr(a,key).expanduser().resolve())
    for x in (a.old,a.h1,a.h2,a.h3):
        if x and (x==a.out or x in a.out.parents or a.out in x.parents):
            p.error('Audit input and I1 output directories must be disjoint')
    a.out.mkdir(parents=True,exist_ok=True)
    lock=os.open(a.out,os.O_RDONLY|os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('Another I1 process is already using this directory')
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
        supervise(a,lock)
    finally:
        os.close(lock)


if __name__=='__main__':
    main()
