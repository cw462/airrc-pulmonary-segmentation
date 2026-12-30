"""Score ready validation cases on CPU and publish each complete M2 stage."""
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

import summarize
from k4_io import image, name, paths
from k4_score import score


ROOT = Path(os.environ["M2"])
POLICIES = {"H1": "h", "K4-C": "k", "M1": "m", "M2-A": "a"}
STAGES = {"A": ("V90k", *POLICIES), "B": tuple(summarize.STEPS)}
CASES = range(64, 80)


def features(i):
    return ROOT / "features" / (name(i) + ".npz")


def predictions(i):
    return {method: ROOT / "pred" / f"{step:05d}" / (name(i) + ".npz")
            for method, step in summarize.STEPS.items()}


def output(i, method):
    return ROOT / "scores" / method / (name(i) + ".json")


def score_case(i, stage):
    with np.load(features(i), allow_pickle=False) as f:
        idx, base = f["idx"], f["base"].astype(bool)
        if stage == "A":
            policies = {m: f[k].astype(bool) for m, k in POLICIES.items()}
    if stage == "B":
        policies = {}
        for m, path in predictions(i).items():
            with np.load(path, allow_pickle=False) as f:
                policies[m] = f["take"].astype(bool)

    sources = paths(i)
    v, geo = image(sources["v"])
    y, _ = image(sources["gt"], geo)
    if not np.array_equal(base, v.ravel()[idx]):
        raise ValueError("M2 features do not agree with the V90k native mask")
    candidates = dict(idx=idx, group=np.arange(len(idx)), add=~base)
    rows = score(y, v, np.asarray(geo[1][::-1]), geo[3], candidates, policies, full=True)
    for row in rows:
        method = row["method"]
        if method in STAGES[stage]:
            dest = output(i, method)
            tmp = dest.with_suffix(".part")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n", encoding="utf-8")
            tmp.replace(dest)


def stage_scores(pool, stage):
    methods = STAGES[stage]
    for method in methods:
        (ROOT / "scores" / method).mkdir(parents=True, exist_ok=True)
    todo = [i for i in CASES if not all(output(i, m).is_file() for m in methods)]
    pending = {}
    print(time.ctime(), stage, "completed", len(CASES) - len(todo), "of", len(CASES), flush=True)
    while todo or pending:
        for i in todo.copy():
            if len(pending) == 2:
                break
            if not features(i).is_file():
                continue
            if stage == "B" and not all(p.is_file() for p in predictions(i).values()):
                continue
            todo.remove(i)
            pending[pool.submit(score_case, i, stage)] = i
        if not pending:
            time.sleep(5)
            continue
        done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
        for f in done:
            f.result()
            pending.pop(f)
            print(time.ctime(), stage, "scored", len(CASES) - len(todo) - len(pending),
                  "of", len(CASES), flush=True)
    summarize.main(ROOT)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as workers:
        for group in STAGES:
            stage_scores(workers, group)
    print(time.ctime(), "M2 scoring complete", flush=True)
    (ROOT / 'report' / 'COMPLETE').write_text(time.ctime())
