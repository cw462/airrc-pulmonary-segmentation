#!/usr/bin/env python3
"""Single-host Linux/WSL launcher for one K1 worker and an optional CPU Probe.
Run from the original PARSE environment. Set --gpus using physical nvidia-smi
indices or full UUIDs, after checking the scheduler's allocation.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent



def save(path, data):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')
    os.replace(tmp, path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def query(fields):
    out = subprocess.check_output(['nvidia-smi', '--query-'+fields,
                                   '--format=csv,noheader,nounits'], text=True, timeout=30)
    return [[v.strip() for v in r] for r in csv.reader(out.splitlines()) if r]


def gpu_table():
    rows = query('gpu=index,uuid,memory.total,memory.free,utilization.gpu')
    allow = os.environ.get('CUDA_VISIBLE_DEVICES')
    if allow is not None:
        allowed = {value.strip() for value in allow.split(',')}
        rows = [r for r in rows if {r[0], r[1]} & allowed]
    return rows


def resolve(specs):
    rows = gpu_table()
    result = []
    for spec in specs:
        hits = [r[1] for r in rows if spec in r[:2] and re.fullmatch(r'GPU-[A-Za-z0-9-]+', r[1])]
        if len(hits) != 1:
            raise ValueError('Select a visible nvidia-smi index or complete GPU UUID: '+spec)
        if hits[0] in result:
            raise ValueError('Two device arguments resolve to the same physical GPU')
        result.append(hits[0])
    return result


def require_idle(uuids):
    rows = {r[1]:r for r in gpu_table()}
    processes = [r for r in query('compute-apps=gpu_uuid') if r and r[0].strip()]
    if any(not r[0].startswith('GPU-') for r in processes):
        raise RuntimeError('Unable to establish GPU process ownership from nvidia-smi')
    busy = {r[0] for r in processes}
    for uid in uuids:
        if uid not in rows or uid in busy:
            raise RuntimeError('Device busy or unavailable: '+uid)
        total, free, usage = map(float, rows[uid][2:])
        if not (total > 0 and free > .90*total and 0 <= usage < 10):
            raise RuntimeError('Device lacks idle headroom: '+uid)


def reserve(uuids):
    """Hold the same host lock as the previous I1 launcher through CUDA startup."""
    locks = {}
    try:
        for uid in sorted(uuids):
            path = '/tmp/parse22-I1-'+uid+'.lock'
            fd = os.open(path, os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW, 0o600)
            locks[uid] = fd
            fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
        require_idle(uuids)
    except BaseException:
        for fd in locks.values():
            os.close(fd)
        raise
    return locks


def env_for(uid, src):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid, PYTHONHASHSEED='2026',
               PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               nnUNet_compile='false')
    search = [str(BASE)] + ([str(src)] if src else [])
    search += [str(Path(s).resolve()) for s in env.get('PYTHONPATH','').split(os.pathsep) if s]
    env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(search))
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS','ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[key] = '1'
    # Keep the original project's allocator settings (including PyTorch 2.1).
    return env


def first_idle(devices, minutes):
    """Hold exactly one job lock. Release all failed attempts before sleeping."""
    end=time.monotonic()+minutes*60
    while True:
        for uid in devices:
            try:
                return uid,reserve([uid])
            except (BlockingIOError,RuntimeError) as exc:
                reason=str(exc)
        remain=end-time.monotonic()
        if remain<=0:
            raise RuntimeError('No requested card is idle or safely queryable: '+reason)
        print('Waiting for ONE free allocated GPU:',devices,'remaining minutes',round(remain/60,2),
              'last check',reason,flush=True)
        time.sleep(min(2,remain))



def parse():
    p=argparse.ArgumentParser(description='Formal K1. Linux/WSL. Never trains on validation or held-out subjects.')
    p.add_argument('mode',choices=('smoke','export','run','parallel'))
    p.add_argument('--out',required=True,type=Path)
    for k in ('cache','src','h3','j3','f3','images','raw'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--gpus',nargs='+')
    p.add_argument('--wait-minutes',type=int,default=0)
    a=p.parse_args()
    for key in ('cache','src','h3','j3','f3','images','raw','out'):
        if getattr(a,key):setattr(a,key,getattr(a,key).expanduser().resolve())
    if a.mode=='smoke':
        if a.gpus or a.src or a.cache:p.error('smoke only needs --out')
        return a
    if not (a.src and a.cache and a.gpus and 1<=len(a.gpus)<=2 and a.wait_minutes>=0):
        p.error('Use --src --out --cache --gpus 0 [1] with a nonnegative wait')
    a.f3=a.f3 or a.src/'f23_20261226/results/F3/config.json'
    for item in [a.src/'val_v2.py',a.src/'data_v2.py',a.f3,BASE/'site_local.py']:
        if not item.is_file():p.error('Missing '+str(item))
    if a.cache==a.out or a.cache in a.out.parents or a.out in a.cache.parents:
        p.error('Use separate sibling locations for --cache and --out')
    ready=(a.cache/'EXPORT_READY.json').is_file()
    if a.mode=='run' and not ready:p.error('Run requires a completed export or verified cache')
    if a.mode=='export' or (a.mode=='parallel' and not ready):
        if not (a.h3 and a.j3 and a.raw and a.h3.is_file() and a.j3.is_file() and a.raw.is_dir()):
            p.error('To create a new cache provide --h3 and --j3 compact checkpoints and --raw imagesTr/labelsTr parent')
    if ready:
        import hashlib
        record=load(a.cache/'EXPORT_READY.json')
        for kind in ('h3','j3'):
            path=getattr(a,kind)
            if path and record[kind+'_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():
                p.error('Specified '+kind+' differs from cached teacher')
    return a


def main():
    a=parse()
    demo=a.mode=='smoke'
    a.out.mkdir(parents=True,exist_ok=True)
    root=os.open(a.out,os.O_RDONLY|os.O_DIRECTORY)
    fcntl.flock(root,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=a.out/'job.json'
    if not state.exists() and any(a.out.iterdir()):
        raise SystemExit('Use new output or a K1-managed root')
    job=load(state) if state.exists() else {}
    identity=dict(src=str(a.src),cache=str(a.cache),demo=demo,f3=str(a.f3),images=str(a.images))
    if job and job.get('inputs')!=identity:raise SystemExit('Output belongs to another study')
    job['inputs']=identity
    save(state,job)
    procs={}
    locks={}
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))

    def start(task,cmd,uid):
        log=a.out/(task+'.log')
        with log.open('ab') as stream:
            stream.write(('\n--- '+datetime.now(timezone.utc).isoformat()+' ---\n').encode())
            stream.flush()
            proc=subprocess.Popen(cmd,cwd=BASE,env=env_for(uid,a.src),stdout=stream,
                    stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(root,*([locks[uid]] if uid else [])))
        print('Started',task,uid or 'CPU',log,flush=True)
        procs[task]=proc
        job[task]=dict(status='running',pid=proc.pid)
        save(state,job)

    def monitor():
        failures=[]
        while procs:
            for name,proc in list(procs.items()):
                rc=proc.poll()
                if rc is None:continue
                procs.pop(name)
                job[name]=dict(status='failed' if rc else 'complete',returncode=rc)
                save(state,job)
                if rc:failures.append(name)
                print(name,'finished',rc,flush=True)
            if procs:time.sleep(1)
        if failures:raise SystemExit('Check logs: '+', '.join(failures))

    def get_gpu():
        if demo:return ''
        pool=resolve(a.gpus)
        uid=job.get('gpu')
        if uid and uid not in pool:raise SystemExit('Resume on the same GPU '+uid)
        uid,acquired=first_idle([uid] if uid else pool,a.wait_minutes)
        locks.update(acquired)
        job['gpu']=uid
        save(state,job)
        return uid

    def worker(mode,uid):
        cmd=[sys.executable,'-u','-m','krun.worker','--mode',mode,'--arm','K1','--out',str(a.out/'K1')]
        if demo:cmd+=['--demo']
        else:
            cmd+=['--site',str(BASE/'site_local.py')]
            for name in (('src','f3','cache','h3','j3','raw') if mode=='export' else ('src','f3','cache','images')):
                if getattr(a,name):cmd+=['--'+name,str(getattr(a,name))]
        start('export' if mode=='export' else 'K1',cmd,uid)

    try:
        ready=None if demo else a.cache/'EXPORT_READY.json'
        if not demo and ready.exists():
            cid=load(ready)['cache_id']
            if 'cache_id' in job and job['cache_id']!=cid:
                raise ValueError('Cache changed since prior launch. Use a new output root.')
            job['cache_id']=cid
            save(state,job)
        uid=None
        if a.mode=='export' or (a.mode=='parallel' and not ready.exists()):
            uid=get_gpu()
            worker('export',uid)
            monitor()
            if not ready.is_file():raise RuntimeError('Export incomplete')
            job['cache_id']=load(ready)['cache_id']
            save(state,job)
            if a.mode=='export':return
        if a.mode=='parallel':
            probe_dir=a.out/'Probe'
            if probe_dir.exists() and not (probe_dir/'train64_summary.csv').is_file():
                probe_dir.rename(a.out/('Probe.partial.'+str(time.time_ns())))
            if not probe_dir.exists():
                start('Probe',[sys.executable,'-u',str(BASE/'probe'/'train64.py'),'--src',os.environ['ROOT'],
                                '--site-dir',str(BASE),'--cache',str(a.cache),'--f3',str(a.f3),'--out',str(probe_dir)],'')
        if uid is None:
            try:uid=get_gpu()
            except (ValueError,RuntimeError):
                if procs:monitor()
                raise
        worker('smoke' if demo else 'run',uid)
        monitor()
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for fd in locks.values():os.close(fd)
        os.close(root)

if __name__=='__main__':main()
