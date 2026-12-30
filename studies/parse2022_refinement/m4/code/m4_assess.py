"""Score ready M4 masks on CPU, publishing each held-out fold as it completes."""
import json
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from m4_data import out, fold, held, poolfile, name, reconstruct, log, js
from m4_guard import apply
from m4_score import evaluate, summarize


WORKERS = 5
GROUPS = ("Probe", "B", "A", "B0", "Final")
FOLDS = {"fold" + f: held(f) for f in "1234"}


def prediction(group, i):
    return out / "pred" / (group + "_" + name(i) + ".npz")


def score_file(group, i):
    return out / "scores" / (group + "_" + name(i) + ".json")


def pool(i):
    return poolfile(fold[i] if i < 64 else "0", i)


def assess(group, i):
    start = time.monotonic()
    with np.load(pool(i)) as data:
        b = reconstruct(data)
    with np.load(prediction(group, i)) as pred:
        idx = pred["idx"]
        base = b.ravel()[idx]
        if group == "Probe":
            proposals = {m: pred[m] for m in ("HU", "Local", "Tree")}
        elif group == "Final":
            proposals = {"M4-final": pred["proposal"]}
        else:
            m = "M4-" + group
            both = pred["proposal"].astype(bool, copy=False)
            proposals = {m: both, m + "-drop": both & base, m + "-add": both & ~base}
            if group == "B" and "C" in pred.files:
                proposals["M4-C"] = pred["C"]

    masks = {m: apply(b, idx, p) for m, p in proposals.items()}
    rows = evaluate(i, b, masks)
    for row in rows:
        m = row["method"]
        if m in proposals:
            take = np.asarray(proposals[m], bool)
            row.update(proposed_drop=int((take & base).sum()), proposed_add=int((take & ~base).sum()),
                       blocked=int(take.sum()) - sum(row[k] for k in
                                   ("fp_removed", "tp_removed", "tp_added", "fp_added")))
    js(score_file(group, i), rows)
    log("SCORED", group, name(i), round(time.monotonic() - start, 1), "s",
        [(r["method"], round(r["dice"], 5)) for r in rows])


def publish(group, completed):
    cohorts = {"validation": range(64, 80)} if group == "Final" else dict(FOLDS, cv=range(64))
    for part, ids in cohorts.items():
        folder = out / "report" / group / part
        marker = folder / "COMPLETE"
        if not completed.issuperset(ids) or marker.is_file():
            continue
        rows = [row for i in ids for row in json.loads(score_file(group, i).read_text())]
        if group == "B":
            # A conditional C arm can have predictions on only some held-out folds.
            n_c = sum(r["method"] == "M4-C" for r in rows)
            if 0 < n_c < len(ids):
                log("PARTIAL_C", part, n_c, "of", len(ids), "not pooled")
                rows = [r for r in rows if r["method"] != "M4-C"]
        summary, _ = summarize(rows, folder)
        js(marker, dict(group=group, scope=part, n=len(ids)))
        log("REPORT", group, part, [(r["method"], round(r["dice"], 5), r["wins"])
                                    for r in summary if r["scope"] == "all"])


def main():
    (out / "scores").mkdir(parents=True, exist_ok=True)
    todo, completed = [], {}
    for group in GROUPS:
        ids = range(64, 80) if group == "Final" else [i for ids in FOLDS.values() for i in ids]
        completed[group] = {i for i in ids if score_file(group, i).is_file()}
        todo.extend((group, i) for i in ids if i not in completed[group])
        publish(group, completed[group])
    log("ASSESS_WAIT", len(todo), "cases")
    pending, retried = {}, set()
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        while todo or pending:
            for job in todo.copy():
                if len(pending) >= WORKERS:
                    break
                group, i = job
                if prediction(group, i).is_file() and pool(i).is_file():
                    pending[executor.submit(assess, group, i)] = job
                    todo.remove(job)
            if not pending:
                if todo:
                    time.sleep(4)
                continue
            done, _ = wait(pending, timeout=4, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                group, i = job
                try:
                    future.result()
                except Exception:
                    log("ASSESS_ERROR", group, name(i), traceback.format_exc())
                    if job in retried:
                        raise
                    retried.add(job)
                    todo.insert(0, job)
                    continue
                completed[group].add(i)
                publish(group, completed[group])
    log("ASSESS_DONE")


if __name__ == "__main__":
    main()
