"""Launch H1 on one GPU and the previous val16 mask audit on CPU, independently."""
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

BASE = Path(__file__).resolve().parent


def write(path, obj):
    temp = path.with_name('.' + path.name + '.writing')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def choose_gpu(spec):
    def query(fields):
        data = subprocess.check_output(
            ['nvidia-smi', '--query-' + fields, '--format=csv,noheader,nounits'],
            text=True, timeout=25)
        return [[x.strip() for x in row] for row in csv.reader(data.splitlines()) if row]

    rows = query('gpu=index,uuid,memory.total,memory.free,utilization.gpu')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        allowed = {value.strip() for value in visible.split(',')}
        rows = [r for r in rows if r[0] in allowed or r[1] in allowed]
    if spec != 'auto':
        matches = [r[1] for r in rows if spec in r[:2]]
        if len(matches) != 1:
            raise RuntimeError('Choose one visible physical GPU number or complete GPU UUID')
        return matches[0]
    busy = {r[0] for r in query('compute-apps=gpu_uuid')}
    idle = []
    for _, uuid, total, free, usage in rows:
        try:
            if uuid not in busy and float(free) > .90 * float(total) and float(usage) < 10:
                idle.append((float(free), uuid))
        except ValueError:
            continue
    if not idle:
        raise RuntimeError('No idle visible GPU. Check the allocation and nvidia-smi.')
    return max(idle)[1]


def environ(gpu, src):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE='1',
               PYTHONHASHSEED='2026')
    # Resolve pre-existing relative search paths before changing the child's cwd.
    search = [str(BASE)] + ([str(src)] if src else [])
    if env.get('PYTHONPATH'):
        search += [str(Path(p).resolve()) for p in env['PYTHONPATH'].split(os.pathsep)]
    env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(search))
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        env[key] = '1'
    if gpu and 'PYTORCH_ALLOC_CONF' not in env:
        env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    return env


def supervise(args, lock):
    root = args.out
    demo = args.mode == 'smoke'
    manifest = root/'h1_job.json'
    identity = dict(study='PARSE2022_H1_v1', demo=demo,
                    src=str(args.src) if args.src else None)
    if manifest.is_file():
        if read(manifest) != identity:
            raise ValueError('Study type or source mismatch. Use a separate --out directory.')
    else:
        if any(root.iterdir()):
            raise ValueError('Use an empty --out directory, separate from previous results.')
        write(manifest, identity)

    tasks = {}
    running = {}
    audit_done = root/'audit_done.json'
    status = root/'tasks.json'

    def record(name, state, **extra):
        tasks[name] = dict(state=state, utc=datetime.now(timezone.utc).isoformat(),
                           **extra)
        write(status, tasks)
        print(name, state, extra, flush=True)

    def start(name):
        log = root/(name+'.log')
        if name == 'audit':
            key = dict(previous=str(args.previous), src=str(args.src))
            if audit_done.is_file():
                mark = read(audit_done)
                if mark.get('input') != key:
                    raise ValueError('Prior audit refers to different inputs. Use a new job for that audit.')
                if (root/mark['report']).is_file():
                    record(name, 'already_complete', report=mark['report'])
                    return
            folder = root/'audit'/str(time.time_ns())
            report = folder/'REPORT.md'
            cmd = [str(BASE/'PARSE2022_ZeroTrain_Audit.py'), '--run', str(args.previous),
                   '--src', str(args.src), '--out', str(folder)]
            gpu = ''
        else:
            folder = root/'H1'
            report = folder/'report'/'REPORT.md'
            cmd = ['-m', 'h1run.worker', '--out', str(folder)]
            if demo:
                gpu = ''
                cmd += ['--demo']
            else:
                gpu = choose_gpu(args.gpu)
                cmd += ['--src', str(args.src), '--site', str(args.site)]
        with log.open('ab') as stream:
            stream.write(('\n--- ' + datetime.now(timezone.utc).isoformat() + ' ---\n').encode())
            stream.flush()
            child = subprocess.Popen(
                [sys.executable, '-u', *cmd], cwd=BASE, env=environ(gpu, args.src),
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                pass_fds=(lock,))
        running[name] = (child, report)
        record(name, 'running', device=gpu or 'CPU', pid=child.pid, log=log.name)

    try:
        # Start the CPU task even if nvidia-smi fails or no GPU is available.
        queue = (['audit'] if args.previous else []) + ([] if args.audit_only else ['H1'])
        for name in queue:
            try:
                start(name)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                record(name, 'failed', error=str(exc))
        while running:
            for name, (child, report) in list(running.items()):
                code = child.poll()
                if code is None:
                    continue
                del running[name]
                if code != 0 or not report.is_file():
                    record(name, 'failed', returncode=code, log=name+'.log',
                           missing_report=not report.is_file())
                    continue
                rel = str(report.relative_to(root))
                if name == 'audit':
                    write(audit_done, dict(input=dict(previous=str(args.previous),
                                                     src=str(args.src)), report=rel))
                record(name, 'complete', report=rel)
            if running:
                time.sleep(1)
    finally:
        for name, (child, _) in running.items():
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            record(name, 'interrupted', log=name+'.log')
    failures = [name for name, item in tasks.items() if item['state']=='failed']
    if failures:
        raise SystemExit('Failed: ' + ', '.join(failures) + '. Check ' + str(status))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'smoke'))
    parser.add_argument('--src', type=Path, help='Original directory with val_v2.py and data_v2.py')
    parser.add_argument('--out', required=True, type=Path, help='New or previously managed H1 job')
    parser.add_argument('--site', type=Path, default=BASE/'site_local.py', help='F23 scoring adapter')
    parser.add_argument('--previous', type=Path, help='Old results containing F2plus, G1 and G1D')
    parser.add_argument('--gpu', default='auto', help='auto, one visible physical GPU index or UUID')
    parser.add_argument('--audit-only', action='store_true', help='Only diagnose previous masks on CPU')
    args = parser.parse_args()
    if args.mode=='run' and not args.src:
        parser.error('run requires --src')
    if args.mode=='smoke' and (args.previous or args.audit_only or args.src):
        parser.error('Use smoke --out NEW_FOLDER without real data')
    if args.audit_only and not args.previous:
        parser.error('--audit-only requires --previous')
    for key in ('src', 'site', 'previous', 'out'):
        p = getattr(args, key)
        if p is not None:
            setattr(args, key, p.expanduser().resolve())
    if args.previous and (args.previous == args.out or args.previous in args.out.parents
                          or args.out in args.previous.parents):
        parser.error('--previous and --out must be separate, non-nested directories')
    args.out.mkdir(parents=True, exist_ok=True)
    # Directory fd avoids touching files in an unmanaged study. Inherited lock protects
    # live children even if the supervisor is killed without a chance to clean up.
    lock = os.open(args.out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This job already has a running supervisor or child.')
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        supervise(args, lock)
    finally:
        os.close(lock)


if __name__ == '__main__':
    main()
