"""One local supervisor for F2+ and G1. The G1D readout uses G1's same training run."""
import argparse, csv, json, multiprocessing as mp, os, subprocess, sys, time, zipfile
from pathlib import Path
from parse_run.common import write,atomic


def cards(spec):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu',
                                  '--format=csv,noheader,nounits'],text=True)
    available=[tuple(t.strip() for t in row) for row in csv.reader(rows.splitlines()) if row]
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed=None if visible is None else visible.split(',')
    available=[r for r in available if allowed is None or r[0] in allowed or r[1] in allowed]
    if spec=='auto':
        procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        busy={line.strip() for line in procs.splitlines()}
        ok=[r for r in available if r[1] not in busy and float(r[3])>.90*float(r[2]) and float(r[4])<10]
        ids=[r[1] for r in sorted(ok,key=lambda r:-float(r[3]))[:2]]
    else:
        ids=[]
        for item in spec.split(','):
            matches=[r[1] for r in available if item.strip() in (r[0],r[1])]
            if len(matches)!=1 or matches[0] in ids:
                raise ValueError("Use one or two distinct visible physical GPU indices or UUIDs")
            ids.append(matches[0])
    if not 1<=len(ids)<=2:
        raise RuntimeError("No appropriate GPU found or more than two devices requested")
    return ids


def summarize(root,demo):
    from parse_run.report import generate
    report=generate(root,final_step=2 if demo else 10000)
    allow=['direction_groups.csv','voxel_edits.csv','REPORT.md','baseline.csv','case_deltas.csv','paired.csv','selection.csv','g1d_vs_g1.csv']
    bundle=root/('DEMO_ONLY.zip' if demo else 'PARSE2022_F2plus_G1_results.zip')
    with atomic(bundle,binary=True) as fh:
        with zipfile.ZipFile(fh,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name in allow:
                f=report.parent/name
                if f.exists():
                    z.write(f,name)
            for arm in ['G1','F2plus']:
                for name in ['training.csv','cache_totals.json']:
                    f=root/arm/name
                    if f.is_file():
                        z.write(f,arm+'/'+name)
    print('Local summary:',report,flush=True)
    print('Local metrics only:',bundle,flush=True)


def launch(args):
    root=Path(args.out)
    demo=args.demo
    root.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(root/'.supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    flag=root/'run_type.json'
    if flag.is_file() and json.loads(flag.read_text())['demo']!=demo:
        raise ValueError("Use separate outputs for simulation and the real study")
    if not flag.exists() and any(p.name!='.supervisor.lock' for p in root.iterdir()):
        raise ValueError("Use an empty, separate study folder")
    write(flag,dict(demo=demo))
    if not demo and (not args.src or not args.site):
        raise ValueError('Use --src DIR_WITH_data_v2 --site LOCAL_SCORE_ADAPTER.py')
    if not demo:
        for p in [Path(args.src)/'val_v2.py',Path(args.src)/'data_v2.py',Path(args.site)]:
            if not p.is_file():
                raise FileNotFoundError(p)
    todo=['G1','F2plus'] if args.arms=='both' else [args.arms]
    gpus=['',''] if demo else cards(args.gpus)
    fail=[]
    running={}
    def start(arm,gpu):
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'_worker','--arms',arm,'--out',str(root)]
        if demo:
            cmd+=['--demo']
        else:
            cmd+=['--src',str(Path(args.src).resolve()),'--site',str(Path(args.site).resolve())]
        if args.no_direction:
            cmd+=['--no-direction']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='2026')
        for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
            env[key]='1'
        env.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
        with (root/(arm+'.log')).open('ab') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        running[arm]=(child,gpu)
        print("Started",arm,"on",gpu or "synthetic CPU","pid",child.pid,flush=True)
    try:
        while todo or running:
            while todo and gpus:
                start(todo.pop(0),gpus.pop(0))
            for a,(child,gpu) in list(running.items()):
                if child.poll() is None:
                    continue
                del running[a]
                gpus.append(gpu)
                if child.returncode:
                    fail.append(a)
                    print('Failed',a,'check',root/(a+'.log'),flush=True)
                else:
                    print('Finished',a,flush=True)
            if running:
                time.sleep(1 if demo else 10)
    except BaseException:
        for child,gpu in running.values():
            if child.poll() is None:
                child.terminate()
        raise
    summarize(root,demo)
    if fail:
        raise SystemExit('Not completed: '+','.join(fail)+'; inspect log and reuse the same command after repair.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['run','smoke','report','_worker'])
    p.add_argument('--src',help='original project directory containing data_v2.py and val_v2.py')
    p.add_argument('--site',help='absolute or relative path of the existing scorer adapter')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--gpus',default='auto',help='auto or physical GPU IDs, e.g. 1,3')
    p.add_argument('--arms',choices=['both','F2plus','G1'],default='both')
    p.add_argument('--no-direction',action='store_true',help='omit optional G1D side readout')
    p.add_argument('--demo',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    args.out=args.out.resolve()
    if args.mode=='report':
        summarize(args.out,json.loads((args.out/'run_type.json').read_text())['demo'])
    elif args.mode=='_worker':
        mp.set_start_method('spawn',force=True)
        import fcntl
        lock=(args.out/(args.arms+'.worker.lock')).open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from parse_run.engine import run
        run(args,args.arms)
    else:
        args.demo=args.mode=='smoke'
        launch(args)
