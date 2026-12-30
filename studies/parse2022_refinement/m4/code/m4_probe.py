"""Four-fold M4 candidate probe, with training-only action cutoffs."""
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from m4_data import out, task, poolfile, featfile, fitted, held, name, log, js, save_np


FOLDS = '1234'
ACTIONS = ('drop', 'add')
METHODS = ('HU', 'Local', 'Tree')
CAPS = (.5, 1., 2.)
REPORT = out / 'report' / 'probe'


def ready(f):
    return all(poolfile(task(f, i), i).exists() and featfile(task(f, i), i).exists()
               for i in range(64))


def read(f, i):
    tag = task(f, i)
    with np.load(poolfile(tag, i)) as p, np.load(featfile(tag, i)) as features:
        return p['idx'], p['base'], p['enabled'], p['target'], features['x'].astype('f')


def train(f, ids):
    rng = np.random.default_rng(2026)
    data = {a: [] for a in ACTIONS}
    for i in ids:
        _, base, enabled, target, x = read(f, i)
        for action in ACTIONS:
            pick = np.flatnonzero(enabled & (base == (action == 'drop')))
            if len(pick):
                sel = rng.choice(pick, 4000, replace=len(pick) < 4000)
                data[action].append((x[sel], target[sel]))
    models = {}
    for action in ACTIONS:
        xs, ys = zip(*data[action])
        model = HistGradientBoostingClassifier(
            max_iter=90, learning_rate=.075, max_leaf_nodes=20, min_samples_leaf=40,
            l2_regularization=2., early_stopping=False, random_state=2026)
        models[action] = model.fit(np.concatenate(xs), np.concatenate(ys))
        log('PROBE_TREE', f, action, sum(map(len, ys)))
    return models


def scores(models, base, enabled, x):
    for action, model in models.items():
        drop = action == 'drop'
        sel = np.flatnonzero(enabled & (base == drop))
        if not len(sel):
            continue
        z = x[sel]
        sign = -1 if drop else 1
        yield action, sel, dict(HU=sign*z[:, 0], Local=sign*z[:, 1],
                                Tree=model.predict_proba(z)[:, 1])


def cutoff(negatives):
    # Correctly retained points have mass one per patient. Strict > respects ties.
    values = np.concatenate(negatives)
    w = np.concatenate([np.full(len(s), 1. / len(s)) for s in negatives])
    order = np.argsort(values)
    j = np.searchsorted(w[order].cumsum(), .99 * len(negatives))
    return float(values[order[j]])


def calibrate(f, ids, models):
    negatives = {a: {m: [] for m in METHODS} for a in ACTIONS}
    for i in ids:
        _, b, en, y, x = read(f, i)
        for a, ix, pred in scores(models, b, en, x):
            keep = ~y[ix]
            if keep.any():
                for m, s in pred.items():
                    negatives[a][m].append(s[keep])
    cuts = {a: {m: cutoff(v) for m, v in controls.items()} for a, controls in negatives.items()}
    for a in ACTIONS:
        cuts[a]['Tree'] = max(cuts[a]['Tree'], .56 if a == 'drop' else .44)
    return cuts


def diagnostics(y, s, take):
    npos = int(y.sum())
    nneg = len(y) - npos
    correct = int(y[take].sum())
    wrong = int(take.sum()) - correct
    row = dict(errors=npos, nonerrors=nneg, corrected=correct, mistakes=wrong,
               recall_pct=100.*correct/npos if npos else None,
               error_pct=100.*wrong/nneg if nneg else None,
               precision_pct=100.*correct/(correct+wrong) if correct+wrong else None)
    order = np.argsort(-s)
    ends = np.r_[0, np.flatnonzero(np.diff(s[order])) + 1, len(s)]
    lost = np.r_[0, np.cumsum(~y[order])][ends]
    for pct in CAPS:
        k = np.searchsorted(lost, pct*nneg/100., side='right') - 1
        suffix = ('%g' % pct).replace('.', 'p')
        row['rank_recall_' + suffix + '_pct'] = (
            100.*int(ends[k]-lost[k])/npos if npos else None)
        row['rank_error_' + suffix + '_pct'] = 100.*int(lost[k])/nneg if nneg else None
    return row


def run_fold(f):
    fit = sorted(fitted(f))
    calib = fit[::6]
    fit = [i for i in fit if i not in calib]
    log('PROBE_BEGIN', f, len(fit), len(calib), len(held(f)))
    with threadpool_limits(limits=1):
        models = train(f, fit)
        cuts = calibrate(f, calib, models)
        policy = dict(fold=f, fit=list(map(name, fit)), calibration=list(map(name, calib)),
                      evaluation=list(map(name, held(f))), cutoff=cuts, seed=2026)
        model_path = out / 'models' / ('Probe_F' + f + '.joblib')
        temp = model_path.with_suffix('.part')
        joblib.dump(dict(models=models, policy=policy), temp, compress=3)
        temp.replace(model_path)
        log('PROBE_CUTOFF', f, cuts)
        rows = []
        for i in held(f):
            idx, b, en, y, x = read(f, i)
            masks = {m: np.zeros(len(idx), bool) for m in METHODS}
            for a, ix, pred in scores(models, b, en, x):
                for m, score in pred.items():
                    take = score > cuts[a][m]
                    masks[m][ix] = take
                    rows.append(dict(fold=f, case=name(i), action=a, method=m,
                                     threshold=cuts[a][m], **diagnostics(y[ix], score, take)))
            save_np(out/'pred'/('Probe_' + name(i) + '.npz'), idx=idx, **masks)
            log('PROBE_PRED', f, name(i), {m: int(z.sum()) for m,z in masks.items()})
        js(REPORT / ('F' + f + '.json'), dict(**policy, rows=rows))
    log('PROBE_DONE', f, len(rows))


def publish(file, rows):
    path = REPORT / file
    tmp = path.with_suffix('.part')
    with tmp.open('w', encoding='utf8', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def summary():
    rows = []
    for f in FOLDS:
        data = json.loads((REPORT/('F'+f+'.json')).read_text())
        rows.extend(data['rows'])
    publish('ranking.csv', rows)
    result = []
    for f in ['all'] + list(FOLDS):
        for a in ACTIONS:
            for m in METHODS:
                items = [r for r in rows if r['action'] == a and r['method'] == m
                         and f in ('all', r['fold'])]
                row = dict(fold=f, action=a, method=m, n=len(items))
                for key in rows[0]:
                    if key.endswith('_pct'):
                        v = [r[key] for r in items if r[key] is not None]
                        row[key] = float(np.mean(v)) if v else None
                        row[key + '_n'] = len(v)
                    elif key in ('errors', 'nonerrors', 'corrected', 'mistakes'):
                        row[key] = sum(r[key] for r in items)
                result.append(row)
                if f == 'all':
                    log('PROBE_MEAN', a, m, row['recall_pct'], row['error_pct'])
    publish('ranking_summary.csv', result)


def main():
    for folder in (REPORT, out/'models', out/'pred'):
        folder.mkdir(exist_ok=True, parents=True)
    todo = [f for f in FOLDS if not (REPORT/('F'+f+'.json')).exists()]
    log('PROBE_WAIT', todo)
    pending = set()
    with ProcessPoolExecutor(max_workers=2) as workers:
        while todo or pending:
            for f in todo.copy():
                if len(pending) == 2:
                    break
                if ready(f):
                    pending.add(workers.submit(run_fold, f))
                    todo.remove(f)
            if pending:
                done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                for job in done:
                    job.result()
            else:
                time.sleep(5)
    summary()
    (REPORT/'FIT_COMPLETE').write_text(time.ctime())
    log('PROBE_FIT_COMPLETE')


if __name__ == '__main__':
    main()
