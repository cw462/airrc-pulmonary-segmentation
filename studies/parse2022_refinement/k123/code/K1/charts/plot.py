"""Plot only complete validation rounds. Optionally append formal K1 measurements."""
import argparse,csv,json,math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Rectangle

def draw(output,real=None,font=None):
    base=Path(__file__).resolve().parent
    if font is None:
        candidates=['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','C:/Windows/Fonts/msyh.ttc','/System/Library/Fonts/PingFang.ttc']
        font=next((x for x in candidates if Path(x).is_file()),None)
    if not font:raise ValueError('Please supply --font path to a Chinese font')
    cjk=FontProperties(fname=str(font))
    dark='#122e48'; slate='#46617c'
    colors={'H1':'#007f76','H3':'#dc6d19','I1':'#8f54a4','J3':'#165ccc','Vmatch':'#8195a9','K1':'#c32854'}
    symbols=dict(zip(colors,['o','s','^','D','x','P']))
    raw=list(csv.DictReader((base/'runs.csv').open()))
    if real:
        folder=Path(real)
        cfg=json.loads((folder/'config.json').read_text())
        if cfg['arm']!='K1' or cfg['demo'] or cfg['seed']!=2026:raise ValueError('Require real K1')
        for t in range(0,10001,2000):
            p=folder/f'val_{t:05d}.csv'
            if not p.exists():break
            rr=list(csv.DictReader(p.open(encoding='utf-8-sig')))
            if len(rr)!=16 or {r['case'] for r in rr}!={f'V{i:02d}' for i in range(1,17)}:raise ValueError('Incomplete K1')
            raw.append(dict(method='K1',step=t,**{m:math.fsum(float(r[m]) for r in rr)/16 for m in ['dice','bdr80','hd95']}))
    groups={k:[r for r in raw if r['method']==k] for k in colors}
    groups={k:r for k,r in groups.items() if len(r)>=2}
    done='K1 已验证至 +'+format(int(groups['K1'][-1]['step']),',')+' 步' if 'K1' in groups else 'K1 尚无验证点'
    fig=plt.figure(figsize=(13.8,10.3),facecolor='white')
    def tx(x,y,t,sz=12,c=slate,**kw):
        fig.text(x,y,t,fontsize=sz,color=c,fontproperties=cjk,**kw)
    tx(.045,.957,'PARSE2022     /     肺动脉分割     /     单种子 2026     /     16 例整例验证',11,'#1355a2')
    tx(.96,.957,done,11,'#1355a2',ha='right')
    tx(.044,.908,'续训过程中，哪一轮同时守住了三项指标？',23,dark)
    tx(.045,.869,'各曲线相对同设备 VesMamba 90k 重测。零线表示持平，浅绿色区域为指标改善方向。',12)
    handles=[]
    for k in groups:
        handles.append(Line2D([],[],color=colors[k],lw=2.3,marker=symbols[k],markersize=6,label=k,ls='--' if k=='Vmatch' else '-'))
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.035,.856),frameon=False,ncol=len(handles),
               labelcolor=dark,fontsize=12,columnspacing=1.9)
    tx(.955,.821,'J3、Vmatch 仅显示已完成的两轮',10.8,slate,ha='right')
    opts=[
      ('dice','Dice ↑','百分点',(-.318,.395),[-.3,-.15,0,.15,.30],'H1  +6,000 步','+0.0320','Dice 均值最高，但分支覆盖下降。','距 88% 还差 0.2953 个百分点。','H1'),
      ('bdr80','BDR80 ↑','百分点',(-2.34,1.96),[-2,-1,0,1,1.5],'H3  +4,000 步','+1.5351','同轮 Dice 下降 0.1237 个百分点。','HD95 增加 0.2495 mm。','H3'),
      ('hd95','HD95 ↓','mm',(-.094,.43),[-.05,0,.1,.2,.3,.4],'J3  +4,000 步','+0.2710','比 2,000 步时缩小了 0.0870 mm，','仍高于原模型。','J3')]
    for i,(metric,label,unit,ylim,ticks,head,number,l1,l2,call) in enumerate(opts):
        y=[.599,.365,.131][i]
        ax=fig.add_axes([.121,y,.57,.178])
        ax.set_axisbelow(True)
        vals=[]
        for k,rs in groups.items():
            delta=[float(r[metric])-float(rs[0][metric]) for r in rs]
            if not all(math.isfinite(x) for x in delta):raise ValueError('nonfinite')
            vals+=delta
            xs=[int(r['step'])/1000 for r in rs]
            ax.plot(xs,delta,color=colors[k],lw=2.25 if k!='Vmatch' else 1.7,marker=symbols[k],markersize=6.6,
                    linestyle='--' if k=='Vmatch' else '-',markeredgewidth=1.35,markerfacecolor='white',
                    zorder=6 if k=='K1' else 2 if k=='Vmatch' else 4,clip_on=False)
        lo,hi=min(ylim[0],min(vals)-.02),max(ylim[1],max(vals)+.02)
        ax.set_ylim(lo,hi)
        ax.set_xlim(-.08,10.12)
        if (lo,hi)==ylim:ax.set_yticks(ticks)
        ax.axhspan(lo if i==2 else 0,0 if i==2 else hi,color='#eaf6f3',zorder=0)
        ax.axhline(0,color='#657a90',lw=1.1,zorder=1)
        ax.set_xticks(range(0,11,2))
        ax.set_xticklabels(['0','2,000','4,000','6,000','8,000','10,000'] if i==2 else ['']*6)
        ax.tick_params(axis='both',length=0,colors=slate,pad=5,labelsize=10)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:'0' if abs(v)<1e-8 else f'{v:+.2f}'))
        ax.grid(axis='x',color='#d9e3ea',lw=.75,ls=':')
        for sp in ax.spines.values():sp.set_visible(False)
        if i==0:
            ax.axhline(.32710643,color='#087b73',lw=1.35,ls=(0,(6,4)))
            ax.text(9.97,.282,'88% 目标线   约 +0.3271',va='center',ha='right',fontproperties=cjk,fontsize=10.6,color='#09665d')
        tx(.045,y+.188,label,13.5,dark)
        tx(.163,y+.189,unit,10.5,slate)
        fig.add_artist(Rectangle((.717,y+.005),.0025,.161,transform=fig.transFigure,color=colors[call],lw=0))
        tx(.738,y+.139,head,12,colors[call])
        tx(.738,y+.093,number+'  '+unit,18,dark)
        tx(.738,y+.053,l1,10.5)
        tx(.738,y+.024,l2,10.5)
    tx(.4,.077,'从 90,000 步权重出发的新增训练步数',11,dark,ha='center')
    tx(.045,.039,'相邻点连接同一方案的实测均值。H1 的 Dice 配对区间跨零。未将 K0 真值辅助上界或合成演练纳入曲线。',10.4)
    tx(.045,.015,'历史数据来自 2026-12-28 GitHub 版本 86ece17。HD95 向下改善，Dice 和 BDR80 向上改善。',10.4)
    fig.savefig(output,dpi=185)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--font',type=Path)
    a=p.parse_args()
    draw(a.out,a.run,a.font)
