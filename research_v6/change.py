"""Paired numerical check of the two competing first actions at each observed switch."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from research_v2.report import export
from .replay import repeated, load
from .flight import law
from .screen import independent


def check(root):
    group = repeated()
    for name in ('replay', 'refitted'):
        tab = pd.read_csv(root/(name+'.csv'))
        for (s, mode), d in tab[(tab.k == 40) & (tab.pool == 'repeat')].groupby(['seed', 'noise']):
            t = d.set_index('policy')
            i, j = int(t.loc['base', 'x']), int(t.loc['AP', 'x'])
            if i == j:
                continue
            hist, pool = load(s, group)
            e, _ = law(hist, [r['row']['design'] for _, r in pool],
                       uniform=mode == 'constant', refit=mode == 'fit')
            for h in range(8):
                a, b = [independent(e, x, int(s)+500+h) for x in (i, j)]
                yield dict(seed=s, noise=mode, rep=h, ordinary=i, joint=j,
                           base_gap=b[0]-a[0], joint_gap=b[1]-a[1],
                           realized=t.loc['base', 'last']-t.loc['AP', 'last'])


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    export(folder, 'change', list(check(folder)))
