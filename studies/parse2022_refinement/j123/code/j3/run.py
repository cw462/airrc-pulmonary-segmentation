#!/usr/bin/env python3
"""Single-host Linux/WSL launcher for one or two GPUs. A worker owns one GPU.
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
ARMS = ('J3','Vmatch')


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


def assignments(root, arms, uids, saved):
    """A prior UUID takes precedence over the slot order when resuming."""
    result = dict(saved)
    for index, arm in enumerate(arms):
        folder = root/arm
        if folder.is_symlink():
            raise ValueError('Refusing symlink for output arm: '+arm)
        path = folder/'config.json'
        uid = result.get(arm, uids[index % len(uids)])
        if path.is_file():
            config = load(path)
            if config.get('arm') != arm or bool(config['demo']) != (uids == ['']):
                raise ValueError('Prior arm or mode differs: '+arm)
            prior = config['gpu_uuid']
            if arm in result and prior != uid:
                raise ValueError('Corrupt GPU assignment: '+arm)
            uid = prior
        if uid not in uids:
            raise ValueError('Resume '+arm+' on its original GPU '+str(uid))
        result[arm] = uid
    return result


def command(args, arm):
    cmd = [sys.executable, '-u', '-m', 'jrun.worker', '--arm', arm, '--out', str(args.out/arm)]
    if args.mode == 'smoke':
        return cmd + ['--demo']
    return cmd + ['--src', str(args.src), '--site', str(BASE/'site_local.py'), '--f3', str(args.f3)]


def now():
    return datetime.now(timezone.utc).isoformat()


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
        time.sleep(min(60,remain))


def supervise(args, root_lock):
    demo = args.mode == 'smoke'
    root = args.out
    manifest, status = root/'j_job.json', root/'tasks.json'
    identity = dict(study='PARSE2022-J3-v1', demo=demo, src=str(args.src), f3=str(args.f3))
    if manifest.exists():
        prior = load(manifest)
        if prior.get('identity') != identity:
            raise ValueError('Launcher identity mismatch. Use a new output directory.')
        saved = prior['bindings']
    else:
        if any(root.iterdir()):
            raise ValueError('Refusing to mix with another study. Use an empty output directory.')
        saved = {}
    states = load(status) if status.exists() else {}
    uids = [''] if demo else resolve(args.gpus)
    locks={}
    if demo:
        mapping = assignments(root, args.arms, uids, saved)
    else:
        # Only one arm per invocation on real data. Never reserve both cards.
        arm=args.arms[0]
        pinned=saved.get(arm)
        cfg=root/arm/'config.json'
        if cfg.exists():
            prev=load(cfg)['gpu_uuid']
            if pinned and pinned!=prev: raise ValueError('Corrupt device assignment')
            pinned=prev
        if pinned and pinned not in uids: raise ValueError('Resume on original GPU '+pinned)
        uid,locks=first_idle([pinned] if pinned else uids,args.wait_minutes)
        uids=[uid]
        try:
            mapping=assignments(root,args.arms,uids,saved)
        except BaseException:
            for fd in locks.values(): os.close(fd)
            raise
    queues = {uid:deque(a for a in args.arms if mapping[a]==uid) for uid in uids}
    active = {}

    def record(arm, state, **extra):
        item = dict(state=state, device=mapping[arm] or 'CPU', utc=now(), **extra)
        states[arm] = item
        save(status, states)
        print(arm, state, item, flush=True)

    used=set()

    def launch(arm, uid):
        fds = (root_lock,)
        if uid:
            # A just-finished CUDA worker can leave one stale utilization sample.
            if uid in used: time.sleep(2)
            require_idle([uid])
            used.add(uid)
            fds += (locks[uid],)
        log = root/(arm+'.log')
        with log.open('ab') as stream:
            stream.write(('\n--- '+now()+' ---\n').encode())
            stream.flush()
            proc = subprocess.Popen(command(args, arm), cwd=BASE, env=env_for(uid, args.src),
                                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                    pass_fds=fds)
        active[uid] = (arm, proc, time.monotonic())
        record(arm, 'running', pid=proc.pid, log=log.name)

    try:
        save(manifest, dict(identity=identity, bindings=mapping))
        for arm in args.arms:
            record(arm, 'queued')
        while active or any(queues.values()):
            for uid, (arm, proc, started) in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del active[uid]
                runtime = round(time.monotonic()-started, 3)
                report = root/arm/'report'/'REPORT.md'
                if rc or not report.is_file() or not (root/arm/'complete.json').is_file():
                    record(arm,'failed',returncode=rc,log=arm+'.log',wall_seconds=runtime)
                else:
                    record(arm,'complete',report=str(report.relative_to(root)),wall_seconds=runtime)
            for uid, queue in queues.items():
                if uid in active:
                    continue
                if not queue:
                    if uid in locks:
                        os.close(locks.pop(uid))
                    continue
                arm = queue.popleft()
                try:
                    launch(arm, uid)
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    if uid in active:
                        raise
                    record(arm, 'failed', error=str(exc))
            if active:
                time.sleep(1)
    finally:
        # Stop only worker process groups created by this invocation.
        for arm, proc, _ in active.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            record(arm, 'interrupted', log=arm+'.log')
        for fd in locks.values():
            os.close(fd)
    failed = [arm for arm in args.arms if states[arm]['state'] != 'complete']
    if failed:
        raise SystemExit('Failed: '+', '.join(failed)+'. Check '+str(status))


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run','smoke'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--src', type=Path)
    parser.add_argument('--f3', type=Path)
    parser.add_argument('--gpus', nargs='+', help='One or two visible physical indices or complete GPU UUIDs')
    parser.add_argument('--arms', nargs='+', choices=ARMS)
    parser.add_argument('--wait-minutes',type=int,default=0,
                        help='Poll once a minute for the first free requested GPU. Zero fails immediately.')
    a = parser.parse_args(argv)
    if a.wait_minutes<0: parser.error('Negative wait time')
    if a.mode == 'smoke':
        if a.src or a.f3 or a.gpus:
            parser.error('Smoke needs only --out and optional --arms')
        a.arms = a.arms or ['J3','Vmatch']
    else:
        if not a.src or not a.gpus or len(a.gpus)>2:
            parser.error('Run needs --src and --gpus with one or two devices')
        a.arms = a.arms or ['J3']
        if len(a.arms)!=1: parser.error('Launch one real arm at a time. Reuse Vmatch if available.')
        a.f3 = a.f3 or a.src/'f23_20261226/results/F3/config.json'
    if len(set(a.arms))!=len(a.arms):
        parser.error('Duplicate arm in --arms')
    for attr in ('out','src','f3'):
        if getattr(a,attr):
            setattr(a,attr,getattr(a,attr).expanduser().resolve())
    if a.mode=='run':
        for path in (a.src/'data_v2.py',a.src/'val_v2.py',a.f3,BASE/'site_local.py'):
            if not path.is_file():
                parser.error('Missing '+str(path))
    return a


def main():
    a = parse()
    a.out.mkdir(parents=True, exist_ok=True)
    fd = os.open(a.out, os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_:sys.exit(143))
        supervise(a,fd)
    except BlockingIOError as exc:
        raise SystemExit('Another job holds this output directory or GPU.') from exc
    finally:
        os.close(fd)


if __name__=='__main__':
    main()
