"""Paired descriptive chart. Deliberately retain both trajectories and failed checks."""
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def figure(root):
    def data(name):
        with (root/(name+'.csv')).open(encoding='utf8') as f:
            return list(csv.DictReader(f))
    runs=data('runs')
    checks=data('verified')
    methods=[r['method'] for r in sorted(data('summary'),key=lambda r:float(r['best']))]
    if len(methods)!=12:
        raise ValueError('Expected the 12 development methods')
    colors=['#116684','#BC5A2B']
    fig,axes=plt.subplots(1,3,figsize=(13.3,6.3),gridspec_kw={'width_ratios':[1.18,1,1]})
    fig.subplots_adjust(left=.105,bottom=.165,top=.78,right=.977,wspace=.17)
    fig.text(.055,.913,'AACBO    /    Paired development runs at 750 m',size=18,weight='bold',color='#102F42')
    fig.text(.055,.852,'12 shared initial designs + 36 active evaluations per run. Each dot represents one seed.',size=11,color='#425567')
    legend=[Line2D([0],[0],marker='o',linestyle='',color=color,label=str(seed))
            for color,seed in zip(colors,[831000,832000])]
    legend.append(Line2D([0],[0],marker='x',linestyle='',color='#384453',label='Primary design failed verification'))
    fig.legend(handles=legend,loc='lower left',bbox_to_anchor=(.045,.017),ncol=3,frameon=False)
    for ax,title in zip(axes,('Best feasible energy, N48','Active feasibility','SOC after grid + trim check')):
        ax.set_title(title,loc='left',fontsize=11,weight='bold',color='#16354B',pad=13)
        ax.set_ylim(len(methods)-.5,-.5)
        ax.set_yticks(range(len(methods)),methods if ax==axes[0] else ['']*len(methods))
        ax.tick_params(axis='both',length=0,pad=6,colors='#34475B',labelsize=10)
        ax.grid(axis='x',color='#DADFE6',lw=.65,zorder=0)
        for k in range(0,len(methods),2):
            ax.axhspan(k-.5,k+.5,facecolor='#F3F6F8',zorder=-1)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_xlabel('kWh  (lower is better)',labelpad=8)
    axes[1].set(xlim=(-3,103),xticks=[0,25,50,75,100])
    axes[1].set_xlabel('% of active evaluations',labelpad=8)
    axes[2].set_xlabel('%   /   65% minimum',labelpad=8)
    axes[2].axvline(65,color='#616B77',linestyle='--',lw=1.15)
    for k,m in enumerate(methods):
        xy=[[],[],[]]
        for j,s in enumerate(('831000','832000')):
            r=next(t for t in runs if t['method']==m and t['seed']==s)
            ch=next(t for t in checks if t['method']==m and t['seed']==s)
            for i,v in enumerate([float(r['best']),100*int(r['feasible'])/36,100*float(ch['primary_check_soc'])]):
                y=k+(.105 if j else -.105)
                xy[i].append((v,y))
                fail=i==2 and ch['primary_pass']=='False'
                axes[i].scatter(v,y,s=48 if fail else 36,marker='x' if fail else 'o',
                                color=colors[j],linewidths=2 if fail else .4,zorder=4)
        for ax,pts in zip(axes,xy):
            ax.plot(*np.array(pts).T,lw=.95,color='#9FAEB9',zorder=2)
    for ax in (axes[0],axes[2]):
        ax.margins(x=.08)
    fig.savefig(root/'pilot.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    figure(Path(sys.argv[1]))
