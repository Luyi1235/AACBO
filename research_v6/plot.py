"""Draw the four diagnostics from the small tables, without opening any flight logs."""
import sys
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(root, target):
    def data(name):
        return pd.read_csv(root/(name+'.csv'), keep_default_na=False)
    ink, blue, red, teal = '#17324A', '#3578AC', '#B95536', '#0B8177'
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
        'axes.spines.left':False, 'axes.spines.bottom':False, 'text.color':ink,
        'axes.labelcolor':ink, 'xtick.color':ink, 'ytick.color':ink, 'axes.titleweight':'bold',
        'axes.titlepad':12, 'axes.titlelocation':'left', 'axes.axisbelow':True,
        'xtick.major.size':0, 'ytick.major.size':0, 'axes.titlesize':12})
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.5))
    fig.subplots_adjust(left=.15, right=.96, top=.92, bottom=.1, wspace=.54, hspace=.59)
    ax = axes[0, 0]
    g = data('control').query("mode=='normal'").set_index('other').loc[
        ['Hidden', 'Ordinary', 'Design', 'Gauge', 'Pair']]
    y = np.arange(len(g))[::-1]
    ax.set_title('A   Gain from joint planning')
    ax.axvline(0, lw=1, color=ink)
    ax.grid(axis='x', color='#E4EAF0')
    ax.errorbar(g.delta*1e3, y, xerr=np.stack([g.delta-g.lo,g.hi-g.delta])*1e3,
                color=blue, marker='o', linestyle='none', capsize=3, markersize=5)
    ax.set_yticks(y, ['Hide reading', 'Fixed design & gauge', 'Design only', 'Gauge only', 'Pair proposal'])
    ax.set_ylim(-.5, 4.5)
    ax.set_xlabel('Extra expected improvement × 1,000   ·   256 supports')
    ax = axes[0, 1]
    a = data('robustness')
    ax.set_title('B   Gauge misalignment')
    ax.axhline(0, lw=1, color=ink)
    x = np.arange(5)
    for i, (k, label, color) in enumerate([('nominal','Nominal',red),('interval','Interval check',teal)]):
        t = a[a.method == k].sort_values('angle')
        ax.bar(x+(.18 if i else -.18), t.delta*1e3, width=.34, color=color, label=label)
    ax.set_xticks(x, ['−15°', '0°', '7.5°', '15°', '30°'])
    ax.set_ylim(-75, 8)
    ax.set_xlabel('Angle error   ·   last case outside the assumed range')
    ax.set_ylabel('Gain vs. ignored gauge × 1,000')
    ax.legend(frameon=False, loc='lower left')
    ax = axes[1, 0]
    ax.set_title('C   Final aircraft energy')
    a = data('flights').query("k==40 and other=='base'")
    labels = ['Excitation','Constant','Refitted']
    for i, (k, label, color) in enumerate([('random', 'Random pools',blue),('repeat','Repeated geometries',red)]):
        t = a.query('pool == @k').set_index('noise').loc[['excitation','constant','fit']]
        x = np.arange(3)+(.08 if i else -.08)
        ax.errorbar(x,t.delta,yerr=np.stack([t.delta-t.lo,t.hi-t.delta]),
                    label=label, color=color, marker='o', capsize=4, linestyle='none')
    ax.axhline(0, color=ink, lw=1)
    ax.set_xticks(np.arange(3), labels)
    ax.set_ylim(-.18,.02)
    ax.set_ylabel('Energy saved vs. JW (kWh)')
    ax.set_xlabel('Error model   ·   10 histories per pool')
    ax.legend(frameon=False, loc='lower left', fontsize=9)
    ax = axes[1, 1]
    a = data('effort')
    ax.set_title('D   First-action planning time')
    ax.grid(axis='x',color='#E4EAF0')
    for i, (k, label, color) in enumerate([('full','All actions',ink),('filtered','Six terms',blue),
                                             ('staged','One then six',teal)]):
        v = a[k].sum()
        ax.barh(2-i,v,color=color,height=.48)
        ax.text(v+1,2-i,f'{v:.1f} s',va='center',color=color,weight='bold')
    ax.set_yticks([2,1,0],['All actions','Six terms','One then six'])
    ax.set_xlim(0,76)
    ax.set_xlabel('Observed seconds   ·   20 historical pools, one process')
    fig.savefig(target,dpi=165,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    draw(Path(sys.argv[1]), Path(sys.argv[2]))
