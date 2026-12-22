"""Render a compact, non-pooled summary of measurement error and action value."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .bundle import RESULTS
from .report import read


def render(dest):
    blue='#145c80'
    teal='#007e76'
    red='#b5532a'
    ink='#1c3045'
    grey='#52708a'
    fig,(ax,b)=plt.subplots(1,2,figsize=(12.8,5.45))
    fig.subplots_adjust(left=.078,right=.968,bottom=.216,top=.75,wspace=.42)
    fig.text(.036,.920,'How much does an extra measurement change?',fontsize=18,weight='bold',color=ink)
    fig.text(.036,.854,'Archived aircraft responses (left) and a controlled decision experiment (right) use different cost scales.',fontsize=11,color=grey)
    d=read(RESULTS,'field')
    t=d[(d.collection=='C10')&(d.objective=='W')]
    for m,name,col in [('ind','Induced only',grey),('level2','Whole trace',blue),('match1','Matched, linear',teal),('match2','Matched, quadratic',red)]:
        v=t[t.method==m].sort_values('noise')
        ax.plot(range(4),v.mae,'o-',color=col,label=name,linewidth=2,markersize=5)
    ax.set_ylim(0,.98)
    ax.set_xticks(range(4),['None',r'$10^{-7}$',r'$10^{-6}$',r'$10^{-5}$'])
    ax.set_ylabel('Mean absolute work error (kWh)',color=grey)
    ax.set_xlabel('Added coefficient noise (standard deviation)',labelpad=10,color=grey)
    ax.set_title('A   |   Cross-mass transfer, 17 C10 families',loc='left',color=ink,weight='bold',fontsize=12,pad=15)
    ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
    dd=read(RESULTS,'reference')
    rows=dd[dd.other=='ordinary'].set_index('case').loc[['nominal','weak','null']]
    for i,(m,r) in enumerate(rows.iterrows()):
        b.plot([r.low,r.high],[i,i],lw=2.5,color=teal)
        b.scatter([r.difference],[i],s=66,color=teal,edgecolors='white',lw=.8,zorder=4)
        b.text(r.difference,i-.175,f"{r.difference:.5f}",ha='center',color=teal,size=10,weight='bold')
        b.text(.034,i+.04,f'{int(r.changed)}/256',color=ink,ha='right',size=10)
    b.set_title('B   |   Planning gain under a known model',loc='left',color=ink,weight='bold',fontsize=12,pad=15)
    b.set_ylim(2.53,-.54)
    b.set_yticks([0,1,2],['Nominal','20× noise','Known slope'])
    b.set_xlim(-.003,.035)
    b.set_xticks([0,.01,.02,.03],['0','0.01','0.02','0.03'])
    b.axvline(0.,color='#9aaaba',lw=1)
    b.set_xlabel('Extra expected improvement (normalized cost)',labelpad=10,color=grey)
    for a in (ax,b):
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=7,labelcolor=ink)
        a.set_axisbelow(True)
        a.grid(axis='y' if a==ax else 'x',color='#e1e9ed')
    fig.text(.036,.055,'A uses one perturbation per source and level. B shows 95% paired bootstrap intervals and counts of changed first actions.',color=grey,size=10)
    fig.savefig(dest,dpi=145,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    render(Path(sys.argv[1]))
