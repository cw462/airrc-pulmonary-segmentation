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
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent
ARMS = ('K2', 'K3')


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


def command(args, arm):
    cmd = [sys.executable, '-u', '-m', 'k23.worker', '--arm', arm, '--out', str(args.out/arm)]
    if args.mode == 'smoke':
        return cmd + ['--demo']
    cmd += ['--src', str(args.src), '--site', str(BASE/'site_local.py'), '--f3', str(args.f3)]
    if arm == 'K2':
        for key in ('v_cache', 'raw', 'images'):
            value = getattr(args, key)
            if value is not None:
                cmd += ['--' + key.replace('_', '-'), str(value)]
    return cmd


def now():
    return datetime.now(timezone.utc).isoformat()


def complete(folder, config):
    marker = folder/'complete.json'
    return bool(config.get('signature') and marker.is_file()
                and load(marker).get('signature') == config['signature']
                and (folder/'report'/'REPORT.md').is_file())


def supervise(args, root_lock):
    demo, root = args.mode == 'smoke', args.out
    manifest, status = root/'k23_job.json', root/'tasks.json'
    identity = dict(study='PARSE2022-K23-v1', demo=demo, src=str(args.src), f3=str(args.f3))
    if manifest.exists():
        job = load(manifest)
        if job.get('identity') != identity:
            raise ValueError('Launcher identity mismatch. Use a new output directory.')
    else:
        if any(root.iterdir()):
            raise ValueError('Refusing to mix with another study. Use an empty output directory.')
        job = dict(identity=identity, bindings={})
    if 'K2' in args.arms:
        opts = {k: str(getattr(args, k)) for k in ('raw', 'images', 'v_cache')}
        if job.setdefault('k2_paths', opts) != opts:
            raise ValueError('K2 source paths changed. Use the same paths or a new output directory.')
    states = load(status) if status.exists() else {}
    pins, active, pending = {}, {}, []

    def record(arm, state, **extra):
        uid = job['bindings'].get(arm)
        item = dict(state=state, device='CPU' if demo else uid, utc=now(), **extra)
        states[arm] = item
        save(status, states)
        print(arm, state, item, flush=True)

    done = []
    for arm in args.arms:
        folder = root/arm
        if folder.is_symlink() or (root/(arm+'.log')).is_symlink():
            raise ValueError('Refusing symlink for output arm or log: '+arm)
        if (folder/'config.json').is_file():
            cfg = load(folder/'config.json')
            uid = cfg['gpu_uuid']
            if cfg['arm'] != arm or cfg['demo'] != demo or uid != job['bindings'].get(arm, uid):
                raise ValueError('Corrupt arm, mode or GPU assignment: '+arm)
            job['bindings'][arm] = uid
            if complete(folder, cfg):
                done.append(arm)
                continue
            pins[arm] = uid
        pending.append(arm)

    uids = [''] if demo else resolve(args.gpus) if pending else []
    for arm, uid in pins.items():
        if uid not in uids:
            raise ValueError('Resume '+arm+' on its original GPU '+str(uid))
    save(manifest, job)
    for arm in done:
        if states.get(arm, {}).get('state') != 'complete':
            record(arm, 'complete', report=arm+'/report/REPORT.md')
        print(arm, 'already complete', flush=True)
    for arm in pending:
        record(arm, 'queued')

    def launch(arm, uid, fd):
        job['bindings'][arm] = uid
        save(manifest, job)
        log = root/(arm+'.log')
        with log.open('ab') as stream:
            stream.write(('\n--- '+now()+' ---\n').encode())
            stream.flush()
            proc = subprocess.Popen(command(args, arm), cwd=BASE, env=env_for(uid, args.src),
                                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                    pass_fds=(root_lock, fd) if uid else (root_lock,))
            active[uid] = (arm, proc, fd, time.monotonic())
        record(arm, 'running', pid=proc.pid, log=log.name)

    # A second card may become available while the first worker is training.
    # Do not charge training time against the external queue timeout.
    deadline = time.monotonic() + args.wait_minutes*60
    next_scan = 0
    try:
        while active or pending:
            for uid, (arm, proc, fd, started) in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del active[uid]
                if uid:
                    os.close(fd)
                duration = round(time.monotonic()-started, 3)
                folder = root/arm
                try:
                    cfg = load(folder/'config.json')
                    ok = (cfg['arm'] == arm and cfg['demo'] == demo
                          and cfg['gpu_uuid'] == uid and complete(folder, cfg))
                except (OSError, ValueError, KeyError, TypeError):
                    ok = False
                if rc or not ok:
                    record(arm, 'failed', returncode=rc, log=arm+'.log', wall_seconds=duration)
                else:
                    record(arm, 'complete', report=arm+'/report/REPORT.md', wall_seconds=duration)
                if pending and uid:
                    time.sleep(2)  # allow utilization samples to settle after CUDA shutdown
                deadline = time.monotonic() + args.wait_minutes*60
                next_scan = 0

            if pending and time.monotonic() >= next_scan:
                blocked = {}
                # Give resumed jobs priority on their original device only.
                for uid in uids:
                    if uid in active or not pending:
                        continue
                    arm = next((a for a in pending if pins.get(a) == uid), None)
                    arm = arm or next((a for a in pending if a not in pins), None)
                    if arm is None:
                        continue
                    try:
                        fd = reserve([uid])[uid] if uid else None
                    except (BlockingIOError, PermissionError, RuntimeError, ValueError,
                            subprocess.SubprocessError) as exc:
                        blocked[uid] = str(exc)
                        continue
                    pending.remove(arm)
                    try:
                        launch(arm, uid, fd)
                    except OSError as exc:
                        if uid in active:
                            raise
                        record(arm, 'failed', error=str(exc))
                    finally:
                        if uid and uid not in active:
                            os.close(fd)
                next_scan = time.monotonic() + 15
                if pending and not active:
                    if time.monotonic() >= deadline:
                        for arm in pending:
                            record(arm, 'timeout', blocked=blocked)
                        break
                    print('Waiting for a free GPU', pending, blocked, flush=True)
                    next_scan = min(next_scan, deadline)
            if active:
                time.sleep(1)
            elif pending:
                time.sleep(max(0, next_scan - time.monotonic()))
    finally:
        # Only signal the process groups created in this invocation. Workers also
        # inherit both locks, so a dying parent cannot cause device reassignment.
        for arm, proc, fd, _ in active.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            if fd is not None:
                os.close(fd)
            record(arm, 'interrupted', log=arm+'.log')
    failed = [arm for arm in args.arms if states[arm]['state'] != 'complete']
    if failed:
        raise SystemExit('Incomplete: '+', '.join(failed)+'. Check '+str(status))


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'smoke'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--src', type=Path)
    parser.add_argument('--f3', type=Path)
    parser.add_argument('--raw', type=Path, help='Optional K2 native dataset root containing imagesTr and labelsTr')
    parser.add_argument('--images', type=Path, help='Optional K2 native validation imagesVa directory')
    parser.add_argument('--v-cache', type=Path, help='Optional complete K1 train64 cache with EXPORT_READY.json')
    parser.add_argument('--gpus', nargs='+', help='Visible nvidia-smi indices or full GPU UUIDs')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--wait-minutes', type=int, default=1440,
                        help='Maximum external wait with no worker running. Zero tries once.')
    a = parser.parse_args(argv)
    if a.wait_minutes < 0 or len(set(a.arms)) != len(a.arms):
        parser.error('Negative wait time or duplicate arm')
    if a.mode == 'smoke':
        if a.src or a.f3 or a.gpus or a.v_cache or a.raw or a.images:
            parser.error('Smoke needs only --out and optional --arms')
    else:
        if not a.src or not a.gpus or len(a.gpus) > 2:
            parser.error('Run needs --src and --gpus with one or two devices')
        a.f3 = a.f3 or a.src/'f23_20261226/results/F3/config.json'
    for attr in ('out', 'src', 'f3', 'v_cache', 'raw', 'images'):
        if getattr(a, attr):
            setattr(a, attr, getattr(a, attr).expanduser().resolve())
    if a.mode == 'run':
        for path in (a.src/'data_v2.py', a.src/'val_v2.py', a.f3, BASE/'site_local.py'):
            if not path.is_file():
                parser.error('Missing '+str(path))
    return a


def main():
    a = parse()
    a.out.mkdir(parents=True, exist_ok=True)
    fd = os.open(a.out, os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_:sys.exit(143))
        supervise(a, fd)
    except BlockingIOError as exc:
        raise SystemExit('Another job holds this output directory.') from exc
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
