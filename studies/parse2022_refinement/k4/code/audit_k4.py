"""Patient-mean Dice for subsets of the changes actually made by K4-C."""
from pathlib import Path
from statistics import mean
import csv


def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def audit(val16_cases, baseline_counts):
    cases=read(val16_cases)
    base={r['case']:r for r in cases if r['method']=='V90k'}
    chosen={r['case']:r for r in cases if r['method']=='K4-C'}
    counts={r['case']:r for r in read(baseline_counts)}
    assert len(base)==16 and base.keys()==chosen.keys()==counts.keys()
    results=[]
    for key,row in chosen.items():
        fp,fn=[int(counts[key][k]) for k in ('original_fp','original_fn')]
        d=float(base[key]['dice'])
        tp=round((fp+fn)*d/(2*(100-d)))
        a,b,c,e=[int(row[k]) for k in ('fix_fn','new_fp','fix_fp','new_fn')]

        def score(added_tp,added_fp,removed_fp,removed_tp):
            return 200*(tp+added_tp-removed_tp)/(2*tp+fp+fn+added_tp+added_fp-removed_fp-removed_tp)

        actual=score(a,b,c,e)
        assert abs(score(0,0,0,0)-d)<1e-8 and abs(actual-float(row['dice']))<1e-8
        results.append(dict(V90k=d,measured=actual,additions_only=score(a,b,0,0),
                            deletions_only=score(0,0,c,e),reject_false_additions_GT=score(a,0,c,e),
                            protect_true_vessels_GT=score(a,b,c,0),correct_edits_only_GT=score(a,0,c,0)))
    return {k:mean(r[k] for r in results) for k in results[0]}


if __name__=='__main__':
    import sys
    print(audit(*sys.argv[1:]))
