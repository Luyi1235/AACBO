"""Regenerate an offline forest plot from paired.csv. No data filtering by effect."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .analysis import read
from .bundle import OUT


def draw(out):
    rows=read(OUT/'paired.csv')
    pairs={(r['suite'],r['case'],r['ref'],r['other']):r for r in rows if r['metric']=='early'}
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.35))
    fig.subplots_adjust(left=.156,right=.963,bottom=.215,top=.765,wspace=.64)
    fig.text(.025,.918,'When does borrowing drag work improve a design?',size=18,weight='bold',color='#172d42')
    fig.text(.026,.86,'Analytic aircraft pools   /   16 paired seeds per cohort   /   Mean best-feasible gap over evaluations 13–18',size=11,color='#496178')
    ax=axes[0]
    labels=[]
    for i,(s,title) in enumerate([('holdout','Cohort 1'),('next','Cohort 2'),('third','Cohort 3')]):
        for k,(c,group) in enumerate([('conversion','Conversion'),('aero','Drag law')]):
            labels.append(title+' · '+group)
            display(ax,pairs[s,c,'Work','Local'],2*i+k)
    ax.set_xlim(-1.7,4.85)
    axes[1].set_xlim(-1.36,.56)
    axes[1].set_xticks([-1.,-.5,0.,.5])
    names=['Local','Work','Corrected','Press','Trace','Binary']
    for i,name in enumerate(names):
        display(axes[1],pairs['third','all','Decision',name],i)
    for a,l,t in zip(axes,[labels,names],['Work minus Local, by mismatch','Decision minus control, cohort 3'],strict=True):
        a.set_title(t,fontsize=12,pad=14,loc='left',weight='bold',color='#172d42')
        a.set_yticks(range(6),l)
        a.set_ylim(5.55,-.55)
        a.spines[:].set_visible(False)
        a.tick_params(axis='both',length=0,pad=6,labelcolor='#344b62',labelsize=10)
        a.set_axisbelow(True)
        a.grid(axis='x',color='#e4e9ee')
        a.axvline(0.,lw=1,color='#708499',zorder=0)
        a.set_xlabel('Difference in early gap (kWh)',size=10,color='#314961',labelpad=8)
    fig.text(.026,.046,'Negative favors the first method. Bars show descriptive 95% seed bootstrap intervals. Only initially feasible cases enter this metric.',size=9.6,color='#496178')
    fig.savefig(out,dpi=150,facecolor='white')
    plt.close(fig)


def display(ax,r,y):
    v,l,h=[float(r[k]) for k in ('delta','low','high')]
    color='#007e78' if v<0 else '#be542f'
    ax.plot([l,h],[y,y],color=color,lw=2.2,solid_capstyle='round')
    ax.scatter([v],[y],color=color,s=58,edgecolor='white',linewidth=.8,zorder=3)
    ax.annotate(f'{v:+.3f}',(v,y),xytext=(0,9),textcoords='offset points',ha='center',
                fontsize=9,color=color,weight='bold')


if __name__=='__main__':
    draw(Path(sys.argv[1]))
