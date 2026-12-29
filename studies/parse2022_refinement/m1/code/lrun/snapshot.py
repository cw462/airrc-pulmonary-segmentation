"""Write only whitelisted coded statistics after complete nonterminal validations."""
import csv
from pathlib import Path
import zipfile
from .common import atomic,table,read,schedule

def experts(folder,upto):
    folder=Path(folder)
    rows=[]
    for s in schedule(False):
        if s>upto:break
        with (folder/f'experts_{s:05d}.csv').open(encoding='utf-8-sig',newline='') as f:
            data=list(csv.DictReader(f))
        if len(data)!=16 or {d['case'] for d in data}!={f'V{n:02d}' for n in range(1,17)}:
            raise ValueError('Incomplete M1 expert attribution')
        r=dict(step=s)
        for key in data[0]:
            if key in ('step','case'):continue
            is_count=key.endswith(('_right','_wrong'))
            r[key]=sum(int(d[key]) for d in data) if is_count else sum(float(d[key]) for d in data)/16
        rows.append(r)
    table(folder/'experts.csv',rows)

def stage(folder,step):
    folder=Path(folder)
    experts(folder,step)
    if step==10000:return
    with atomic(folder/'PARSE2022_M1_progress.zip',binary=True) as f:
        with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name in ('REPORT.md','selection.csv','validation.csv','paired.csv','case_deltas.csv',
                         'direction_groups.csv','regions.csv','branch_summary.csv','action_summary.csv'):
                z.write(folder/'report'/name,name)
            for name in ('training.csv','experts.csv','params.json'):
                z.write(folder/name,name)
            for t in schedule(False):
                if t>step:break
                for stem in ('actions','branch_flips','edit_regions','experts'):
                    name=f'{stem}_{t:05d}.csv'
                    z.write(folder/name,name)
