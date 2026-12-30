"""Choose on training-fold results and evaluate a single locked configuration."""
import csv
from m4_infer import *
def choose():
    path=out/'report'/'selection.json'
    if path.is_file():return json.loads(path.read_text())['chosen']
    rows=[]
    for mode in ('B','A','B0'):
        with (out/'report'/mode/'cv'/'summary.csv').open() as f:
            data={(r['scope'],r['fold'],r['method']):r for r in csv.DictReader(f)}
        def get(method,fold=''):
            return data['fold' if fold else 'all',fold,method]
        row=get('M4-'+mode)
        better=sum(float(get('M4-'+mode,j)['dice'])>float(get('M2-B',j)['dice']) for j in '1234')
        delta=float(row['dice'])-float(get('M2-B')['dice'])
        eligible=bool(int(row['six_pass']) and int(row['branch_pass']) and delta>0)
        rows.append(dict(method=mode,delta=delta,eligible=eligible,positive_folds=better,lost=int(row['b_gained_lost'])))
    ok=[r for r in rows if r['eligible']]
    if ok:
        chosen=max(ok,key=lambda x:(x['lost']==0,x['positive_folds']>=3,x['delta']))['method']
    else:chosen='B'
    js(path,dict(chosen=chosen,candidates=rows,priority_B_diagnostic=not bool(ok)))
    log('TRAINING_SELECTION',chosen,rows)
    return chosen

if __name__=='__main__':
    lane=int(sys.argv[1])
    mode=choose()
    torch.set_num_threads(1)
    if not trained(mode,'0').exists():train(mode,'0',lane)
    gc.collect()
    torch.cuda.empty_cache()
    if not marker(mode,'0').is_file():do_fold(mode,'0',lane)
    log('FINAL_PREDICTIONS_DONE',mode)
