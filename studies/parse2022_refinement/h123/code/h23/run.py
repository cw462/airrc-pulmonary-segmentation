"""Start H2 and H3 as independent 10k jobs on idle GPUs. Linux/WSL only."""
import argparse
import csv
from datetime import datetime, timezone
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


BASE = Path(__file__).resolve().parent
ARMS = ('H2', 'H3')
STUDY = 'PARSE2022_H23_v1'


def write(path, value):
    pending = path.with_name('.' + path.name + '.writing')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(pending, path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def query(fields):
    result = subprocess.check_output(
        ['nvidia-smi', '--query-'+fields, '--format=csv,noheader,nounits'],
        text=True, timeout=25)
    return [[x.strip() for x in row] for row in csv.reader(result.splitlines()) if row]


def idle_cards(spec):
    """Only full GPUs visible to this job. Explicit requests must also be idle."""
    rows = query('gpu=index,uuid,memory.total,memory.free,utilization.gpu')
    busy = {row[0] for row in query('compute-apps=gpu_uuid')}
    masks = []
    for key in ('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','SLURM_STEP_GPUS','SLURM_JOB_GPUS'):
        mask = os.environ.get(key)
        if mask is not None and not (key == 'NVIDIA_VISIBLE_DEVICES' and mask == 'all'):
            masks.append({x.strip() for x in mask.split(',')})
    order = []
    by_id = {}
    for index, uuid, total, free, usage in rows:
        if any(uuid not in mask and index not in mask for mask in masks):
            continue
        if uuid in busy or not re.fullmatch(r'GPU-[a-zA-Z0-9-]+',uuid):
            continue
        try:
            if float(free) > .90*float(total) and 0 <= float(usage) < 10:
                order.append((float(free),uuid))
                by_id[index] = by_id[uuid] = uuid
        except ValueError:
            continue
    if spec == 'auto':
        return [uuid for _,uuid in sorted(order,reverse=True)]
    requested = [by_id.get(x.strip()) for x in spec.split(',')]
    if not 1 <= len(requested) <= 2 or None in requested or len(set(requested)) != len(requested):
        raise RuntimeError('Use one or two distinct, visible, idle physical GPU indices or full UUIDs.')
    return requested


def reserve(spec, limit, attempts=1):
    # Also close the startup race between two jobs using this same launcher.
    # H1 and unrelated jobs are checked through nvidia-smi, never signalled.
    for attempt in range(attempts):
        if attempt:
            time.sleep(2)
        try:
            candidates = idle_cards(spec)
        except RuntimeError:
            if attempt+1 == attempts:
                raise
            continue
        result = []
        try:
            for uuid in candidates:
                path = Path(tempfile.gettempdir()) / f'parse23-{os.getuid()}-{uuid}.lock'
                fd = os.open(path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
                try:
                    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    continue
                except BaseException:
                    os.close(fd)
                    raise
                result.append((uuid,fd))
                if len(result) == limit:
                    break
            if result:
                return result
        except BaseException:
            for _,fd in result:
                os.close(fd)
            raise
    raise RuntimeError('No idle GPU visible to this job. Check the allocation, CUDA_VISIBLE_DEVICES and nvidia-smi.')


def child_env(uuid,src):
    paths = [str(BASE)] + ([str(src)] if src else [])
    if os.environ.get('PYTHONPATH'):
        paths += [str(Path(p).resolve()) for p in os.environ['PYTHONPATH'].split(os.pathsep)]
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONHASHSEED='2026',
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join(dict.fromkeys(paths)))
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS','ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS','BLIS_NUM_THREADS'):
        env[key] = '1'
    if uuid and 'PYTORCH_ALLOC_CONF' not in env:
        env.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    return env


def overview(root,demo):
    from h23run.overview import summarize
    print('Local overview',summarize(root,demo),flush=True)


def supervise(args,lock):
    root = args.out
    mark = root/'run_type.json'
    if args.mode == 'report':
        state = read(mark)
        if state.get('study') != STUDY or type(state.get('demo')) is not bool:
            raise ValueError('Choose an H2/H3 job directory.')
        overview(root,state['demo'])
        return

    demo = args.mode == 'smoke'
    identity = dict(study=STUDY,demo=demo,src=str(args.src) if not demo else None,
                    site=str(args.site) if not demo else None)
    if not demo:
        for p in (args.src/'data_v2.py',args.src/'val_v2.py',args.site):
            if not p.is_file():
                raise FileNotFoundError(p)
    if mark.exists():
        if read(mark) != identity:
            raise ValueError('Job, study type, source or evaluator changed. Use a new output directory.')
    else:
        if any(root.iterdir()):
            raise ValueError('Use an empty --out directory, separate from H1 and previous experiments.')
        write(mark,identity)

    todo = list(ARMS) if args.arms == 'both' else [args.arms]
    status = root/'tasks.json'
    tasks = read(status) if status.is_file() else {}
    running = {}
    failed = []
    pool = []

    def record(arm,state,**more):
        tasks[arm] = dict(state=state,utc=datetime.now(timezone.utc).isoformat(),**more)
        write(status,tasks)
        print(arm,state,more,flush=True)

    def start(arm,gpu,card_fd):
        log = root/(arm+'.log')
        cmd = [sys.executable,'-u','-m','h23run.worker','--arm',arm,'--out',str(root/arm)]
        cmd += ['--demo'] if demo else ['--src',str(args.src),'--site',str(args.site)]
        env=child_env(gpu,args.src)
        if arm == 'H2':
            env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        with log.open('ab') as stream:
            stream.write(('\n--- '+datetime.now(timezone.utc).isoformat()+' ---\n').encode())
            stream.flush()
            child = subprocess.Popen(cmd,cwd=BASE,stdout=stream,stderr=subprocess.STDOUT,
                env=env,start_new_session=True,
                pass_fds=(lock,) if card_fd is None else (lock,card_fd))
        running[arm] = child,card_fd
        record(arm,'running',device=gpu or 'synthetic CPU',pid=child.pid,log=log.name)

    try:
        for arm in todo:
            record(arm,'queued')
        first = True
        while todo or running:
            if todo and not running and not pool:
                try:
                    # Recheck occupancy after a single-card predecessor exits.
                    pool = ([('',None)]*len(todo) if demo else
                            reserve(args.gpus,len(todo),attempts=1 if first else 6))
                    first = False
                except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:
                    for arm in todo:
                        failed.append(arm)
                        record(arm,'not_started',error=str(exc))
                    todo.clear()
                    break
            while todo and pool:
                arm = todo.pop(0)
                gpu,fd = pool.pop(0)
                try:
                    start(arm,gpu,fd)
                except (OSError,subprocess.SubprocessError) as exc:
                    if arm in running:
                        raise
                    if fd is not None:
                        os.close(fd)
                    failed.append(arm)
                    record(arm,'failed',error=str(exc))
            for arm,(child,fd) in list(running.items()):
                code = child.poll()
                if code is None:
                    continue
                if fd is not None:
                    os.close(fd)
                del running[arm]
                report = root/arm/'report'/'REPORT.md'
                if code or not report.is_file():
                    failed.append(arm)
                    record(arm,'failed',returncode=code,missing_report=not report.is_file(),log=arm+'.log')
                else:
                    record(arm,'complete',report=str(report.relative_to(root)))
            if running:
                time.sleep(1 if demo else 5)
    finally:
        for _,fd in pool:
            if fd is not None:
                os.close(fd)
        for arm,(child,fd) in running.items():
            if child.poll() is None:
                try:
                    os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError:
                    pass
            if fd is not None:
                os.close(fd)
            record(arm,'interrupted',log=arm+'.log')

    overview(root,demo)
    if failed:
        raise SystemExit('Incomplete: '+', '.join(failed)+'. Inspect '+str(status)+' and reuse the same command.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('run','smoke','report'))
    p.add_argument('--out',type=Path,required=True,help='Dedicated H2/H3 job directory')
    p.add_argument('--src',type=Path,help='Existing source with data_v2.py and val_v2.py')
    p.add_argument('--site',type=Path,default=BASE/'site_local.py')
    p.add_argument('--arms',choices=('both',*ARMS),default='both')
    p.add_argument('--gpus',default='auto',help='auto or visible physical indices / UUIDs, e.g. 1,3')
    args = p.parse_args()
    if args.mode=='run' and not args.src:
        p.error('run requires --src')
    if args.mode=='smoke' and args.src:
        p.error('smoke does not use real data')
    for key in ('src','out','site'):
        x=getattr(args,key)
        if x is not None:
            setattr(args,key,x.expanduser().resolve())
    if args.mode!='report':
        args.out.mkdir(parents=True,exist_ok=True)
    lock = os.open(args.out,os.O_RDONLY|os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('This job is active. Inspect tasks.json instead of starting a second launcher.')
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
        supervise(args,lock)
    finally:
        os.close(lock)


if __name__ == '__main__':
    main()
