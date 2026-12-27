"""Run-local I/O and fixed protocol. No cloud upload or external services."""
import csv, hashlib, json, os, tempfile
from contextlib import contextmanager
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()


@contextmanager
def atomic(path,binary=False):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    f=tempfile.NamedTemporaryFile(dir=p.parent,mode='wb' if binary else 'w',
            encoding=None if binary else 'utf-8',newline=None if binary else '',delete=False)
    try:
        with f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name,p)
    finally:
        if os.path.exists(f.name):
            os.unlink(f.name)


def write(p,value):
    with atomic(p) as out:
        json.dump(value,out,ensure_ascii=False,allow_nan=False,indent=2,default=str)


def read(p):
    return Path(p).read_text(encoding="utf-8")


def table(p,rows):
    if not rows:
        raise ValueError("Empty table")
    with atomic(p) as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def schedule(arm,demo=False):
    if demo:
        return [1,2]
    if arm=='F2plus':
        return [500,1000,1500,2000,2500,3000,4000,6000,8000,10000]
    return [2000,4000,6000,8000,10000]


def check_split(split):
    tr,va,te=[list(split[k]) for k in ('train','val','test')]
    ids=tr+va+te
    if (len(tr),len(va),len(te))!=(64,16,20) or len(set(ids))!=100:
        raise ValueError("Expected 64+16+20 disjoint subject IDs")
    if any(not isinstance(i,str) or i in ('','.','..') or '/' in i or chr(92) in i for i in ids):
        raise ValueError("Expected unambiguous case IDs")
    return tr,va
