"""Plot an analysis.json snapshot, including incomplete pilots explicitly."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openai_stability import EFFORTS


def plot(source, target):
    data=json.loads(Path(source).read_text())
    rows=data['sampling']
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    colors=dict(zip(EFFORTS,['#5276a7','#428c7b','#c88b38','#ac596b']))
    for x,e in enumerate(EFFORTS):
        info=data['forecast_repeatability'][e]
        values=[v for c in info['conditions'].values() for v in c['pairwise_tv']]
        if values:
            offsets=[(i-(len(values)-1)/2)*.025 for i in range(len(values))]
            axes[0].scatter([x+o for o in offsets],values,color=colors[e],s=25,alpha=.65)
            axes[0].scatter([x],[info['mean_pairwise_tv']],color=colors[e],marker='_',s=400)
        completed=info.get('scheduled',info['attempted'])
        axes[0].text(x,1.02,f"{info['valid']} valid / {completed} finished",ha='center',fontsize=8)
        selected=[r for r in rows if r['effort']==e]
        if len(selected)==3:
            repeat_count=len(selected[0]['tv_to_forecasts'])
            per_repeat=[sum(r['tv_to_forecasts'][i] for r in selected)/3 for i in range(repeat_count)]
            axes[1].scatter([x+(i-(repeat_count-1)/2)*.08 for i in range(repeat_count)],
                            per_repeat,color=colors[e],s=40)
            axes[1].text(x,1.02,'n='+','.join(str(r['n']) for r in selected),ha='center',fontsize=8)
            checkpoints=sorted(set.intersection(*(set(c['n'] for c in r['checkpoints']) for r in selected)))
            curve=[]
            for n in checkpoints:
                values=[v for r in selected for c in r['checkpoints'] if c['n']==n for v in c['tv_to_forecasts']]
                curve.append(sum(values)/len(values))
            axes[2].plot(checkpoints,curve,'o-',label=e,color=colors[e])
    for ax in axes[:2]:
        ax.set_xticks(range(4),EFFORTS)
        ax.set_xlim(-.5,3.5)
        ax.set_ylim(-.03,1.1)
        ax.set_xlabel('Forecast and actor effort (matched)')
    axes[0].set(title='A  Forecast repeatability',ylabel='Pairwise TV between predictions')
    axes[1].set(title='B  Prediction versus sampled actions',ylabel='Mean TV across three fixed branches')
    axes[2].set(title='C  Sensitivity to sample count',xlabel='Valid action samples per branch',ylabel='Mean TV across branches and forecasts',ylim=(-.03,1.03))
    if axes[2].lines:axes[2].legend(frameon=False)
    for ax in axes:
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Fixed-state snapshot: three independent forecasts planned per effort',fontsize=16)
    fig.supxlabel('One chess puzzle; Qxh4 followed by Rxh4 / Bf3+ / Bh3+. Dots are not independent puzzle replicates.\n'
                  'Only valid forecasts are evaluated; missing samples remain missing. Lower TV is better.',fontsize=9)
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(target,dpi=220)
    fig.savefig(target.with_suffix('.pdf'))
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('target');args=p.parse_args()
    plot(args.source,args.target)
