"""Patient-level variation of changes between fixed PARSE2022 validation masks."""
import csv
import json
import statistics
from pathlib import Path
from argparse import ArgumentParser

PAIRS = (
    ('M2-B', 'V90k'), ('M3-A1', 'V90k'), ('M3-A2', 'V90k'), ('M3-B', 'V90k'),
    ('M3-A1', 'M2-B'), ('M3-A2', 'M2-B'), ('M3-B', 'M2-B'),
    ('M3-A2', 'M3-A1'), ('M3-B', 'M3-A2')
)
MEASURES = ('fp_ml', 'fn_ml', 'dice', 'cldice', 'nsd', 'tsens', 'bdr80', 'hd95')


def patient(folder, case):
    methods = {}
    for prefix in ('', 'path_'):
        src = folder / f'{prefix}{case}.json'
        for row in json.loads(src.read_text(encoding='utf-8')):
            if row['case'] != case:
                raise ValueError('Mismatched development case')
            metrics = {k: row[k] for k in MEASURES}
            if methods.setdefault(row['method'], metrics) != metrics:
                raise ValueError('Inconsistent shared reference masks')
    return methods


def aggregate(cases):
    for name, control in PAIRS:
        for key in MEASURES:
            delta = [c[name][key] - c[control][key] for c in cases]
            loo = [statistics.fmean(delta[:i] + delta[i+1:]) for i in range(len(delta))]
            unit = 'mL' if key.endswith('_ml') else 'mm' if key == 'hd95' else 'pp'
            q1, mid, q3 = statistics.quantiles(delta, n=4, method='inclusive')
            better = (lambda d: d < 0) if unit != 'pp' else (lambda d: d > 0)
            yield dict(method=name, control=control, metric=key, unit=unit, n=len(delta),
                       mean=statistics.fmean(delta), q25=q1, median=mid, q75=q3,
                       improved=sum(map(better, delta)), tied=delta.count(0),
                       declined=sum(better(-x) for x in delta),
                       loo_mean_min=min(loo), loo_mean_max=max(loo),
                       loo_means_improved=sum(map(better, loo)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scores', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cases = [patient(args.scores, f'V{i:02}') for i in range(1, 17)]
    rows = list(aggregate(cases))
    with args.output.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
