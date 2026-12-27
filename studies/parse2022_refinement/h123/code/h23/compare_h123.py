"""Optional comparison of finished runs. Reads only local configs and val16 summaries.
Never starts H1, changes weights, or reads any held-out case or output.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from h23run.report import STEPS,CORE,METRICS,_read,_avg
from h23run.common import atomic


def read_arm(folder,arm):
    def get(name):
        return json.loads((folder/name).read_text(encoding='utf-8'))
    cfg=get('config.json')
    completed=get('complete.json')
    selected=get('selected.json')
    if (cfg.get('arm')!=arm or cfg.get('seed')!=2026 or cfg.get('final')!=10000 or
        completed.get('final')!=10000 or any(x.get('demo') is not False for x in (cfg,selected,completed))
        or not cfg.get('teacher_sha256') or selected.get('teacher_sha256')!=cfg['teacher_sha256']
        or not cfg.get('signature') or any(x.get('signature')!=cfg['signature'] for x in (completed,selected))):
        raise ValueError(arm+' is a demo, incomplete or a different protocol')
    val={i:_read(folder/f'val_{i:05d}.csv',False) for i in (0,*STEPS)}
    k=max(STEPS,key=lambda i:_avg(val[i]['dice']))
    if selected.get('step')!=k or selected.get('arm')!=arm:
        raise ValueError('Selection mismatch in '+arm)
    return cfg['teacher_sha256'],val,k


def compare(job,h1):
    if not (h1/'config.json').is_file():
        h1=h1/'H1'
    data={a:read_arm(p,a) for a,p in [('H1',h1),('H2',job/'H2'),('H3',job/'H3')]}
    if len(set(v[0] for v in data.values()))!=1:
        raise ValueError('The three studies did not use the same V90k file')
    text=['# PARSE2022 三组已完成的单种子开发结果','',
          '各组同一 V90k 权重，按各自设备复测的 V 计算候选减基线。百分指标的差用百分点，HD95 用 mm。','']
    consistent=all(np.array_equal(vals[0][m],data['H1'][1][0][m]) for _,vals,_ in data.values() for m in METRICS)
    text+=['三组的 12 项基线逐例一致。' if consistent else
           '各设备的基线不完全相同。仅解释各自对照，先复核病例映射、评价代码与同卡输出，不作直接排名。','']
    for title,which in [('公共五轮中按 Dice 选中','selected'),('固定终点','fixed')]:
        text+=['## '+title,'','| 组别 | 步数 | Dice | ΔDice | BDR80 | ΔBDR80 | HD95 | ΔHD95 | 三项均值 |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---|']
        for name,(_,vals,k) in data.items():
            step=k if which=='selected' else STEPS[-1]
            avg={m:_avg(vals[step][m]) for m in CORE}
            diff={m:_avg(vals[step][m]-vals[0][m]) for m in CORE}
            keep=diff['dice']>0 and diff['bdr80']>=0 and diff['hd95']<=0
            stage='超过 88% 并守住约束' if keep and avg['dice']>88. else '有进展' if keep else '未通过'
            fields=' | '.join(f'{avg[m]:.6f} | {diff[m]:+.6f}' for m in CORE)
            text.append(f'| {name} | {step} | {fields} | {stage} |')
        text.append('')
    text+=['固定终点仅作对照。不得重新选择轮次。配对区间、个体差异和去一例分析见各组原报告。三组使用同批验证病例，不能推断跨种子表现或公开基准排名。']
    p=job/'H123_comparison.md'
    with atomic(p) as handle:
        handle.write('\n'.join(text)+'\n')
    return p


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--h1',type=Path,required=True)
    args=parser.parse_args()
    print(compare(args.job,args.h1))
