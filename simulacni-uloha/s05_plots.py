"""Konvergence jednotlivých seedů (vedle původního mediánového grafu)."""
from pathlib import Path


def individual_convergence(history, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = list(dict.fromkeys(r['method'] for r in history))
    ks=sorted({int(r['games_per_candidate']) for r in history})
    fig,axes=plt.subplots(len(methods),len(ks),figsize=(4.5*len(ks),2.5*len(methods)+1),sharey=True,squeeze=False)
    for i,m in enumerate(methods):
        for j,k in enumerate(ks):
            ax=axes[i,j]
            groups={}
            for r in history:
                if r['method']==m and int(r['games_per_candidate'])==k:
                    groups.setdefault(int(r['run']),[]).append((int(r['games_used']),float(r['best_mean'])))
            for run, points in sorted(groups.items()):
                x,y=zip(*sorted(points)); ax.step(x,y,where='post',linewidth=1,label=str(run))
            if i==0: ax.set_title(f'{k} her / kandidát')
            if j==0: ax.set_ylabel(m+'\nSmazané řady / hra')
            if i==len(methods)-1: ax.set_xlabel('Spotřebované hry')
            ax.grid(alpha=.25)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,title='Běh',loc='lower center',ncol=min(10,len(labels)),bbox_to_anchor=(.5,0))
    fig.tight_layout(rect=(0,.06,1,1)); fig.savefig(Path(output)/'prubehy_jednotlivych_behu.png',dpi=150); plt.close(fig)
