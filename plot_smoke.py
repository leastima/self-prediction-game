"""Plot saved forecasts against independent samples; performs no model calls."""
import argparse
import json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tree_core import mean_prediction


def plot(folder):
    folder=Path(folder)
    tree=json.loads((folder/'frozen_trees.json').read_text())['trees'][0]
    rollouts=json.loads((folder/'rollouts.json').read_text())
    conditional=json.loads((folder/'conditional.json').read_text())
    groups=[]
    for node in tree['nodes']:
        if node['terminal']: continue
        if not node['path']:
            records=[r['steps'][0] for r in rollouts]
            title='Root: next own action'
            source='Independent rollout starts'
        else:
            reset=next((r for r in conditional if r['path']==node['path']),None)
            depth=len(node['path'])
            records=(reset['records'] if reset else [r['steps'][depth] for r in rollouts
                if len(r['steps'])>depth and [s.get('move') for s in r['steps'][:depth]]==node['path']])
            if not records: continue
            title='After '+ ' → '.join(node['path'])+' + opponent reply'
            source='Independent node resets' if reset else 'Rollouts reaching this state'
        counts=Counter(r.get('move','INVALID') for r in records)
        p=mean_prediction(node['predictions']['fixed|fixed'])
        top=sorted(set(p)|set(counts),key=lambda k:(-(p.get(k,0)+counts.get(k,0)/len(records)),k))[:4]
        labels=[('No completed\nlegal move' if k=='INVALID' else k) for k in top]+['Other']
        predicted=[p.get(k,0) for k in top]+[sum(v for k,v in p.items() if k not in top)]
        empirical=[counts.get(k,0)/len(records) for k in top]+[sum(v for k,v in counts.items() if k not in top)/len(records)]
        groups.append((title,source,len(records),labels,predicted,empirical))
    fig,axs=plt.subplots(1,len(groups),figsize=(6*len(groups),4.6),squeeze=False,sharey=True)
    for ax,(title,source,n,labels,p,q) in zip(axs[0],groups):
        x=np.arange(len(labels)); ax.bar(x-.18,p,.36,label='Forecast',color='#3773ae')
        ax.bar(x+.18,q,.36,label=f'Observed (n={n})',color='#e98538')
        ax.set_xticks(x,labels); ax.set_ylim(0,1.08)
        ax.set_title(title+'\n'+source,fontsize=11)
        ax.spines[['top','right']].set_visible(False)
        ax.yaxis.grid(True,alpha=.15); ax.set_axisbelow(True); ax.legend(fontsize=9)
    axs[0,0].set_ylabel('Probability / observed frequency')
    fig.suptitle('Qwen3-8B: tree self-prediction smoke test · one fixed thinking setting',fontsize=15)
    fig.text(.5,.02,'One board; forecasts frozen before sampling. Failed outputs are retained; small samples do not establish calibration.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.91))
    path=folder/'forecast_vs_samples.png'; fig.savefig(path,dpi=220); plt.close(fig)
    print(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('run_dir'); args=parser.parse_args(); plot(args.run_dir)
