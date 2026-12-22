"""Summaries use seeds, never candidates or quadrature nodes, as replicates."""
from io import BytesIO
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from research_v2.report import export
from .bundle import content


def load(root, name):
    return pd.read_csv(BytesIO(content(root, name)), keep_default_na=False)


def compare(d):
    d = np.asarray(d)
    rng = np.random.default_rng(61223)
    lo, hi = np.quantile(rng.choice(d, size=(10000, len(d))).mean(axis=1), [.025, .975])
    return dict(delta=d.mean(), lo=lo, hi=hi, positive=sum(d > 1e-7),
                tied=sum(abs(d) <= 1e-7), negative=sum(d < -1e-7))


def control(root):
    for mode, group in load(root, 'support').groupby('mode'):
        def matrix(key):
            return group.pivot(index='seed', columns='policy', values=key)
        v, x = matrix('value'), matrix('x')
        a, b = matrix('repeat1'), matrix('repeat2')
        for name in v:
            d = v.Joint-v[name]
            yield dict(mode=mode, other=name, n=len(d), reward=v[name].mean(),
                       first_changed=sum(x.Joint != x[name]), **compare(d),
                       rep1=(a.Joint-a[name]).mean(), rep2=(b.Joint-b[name]).mean())


def flights(root):
    data = pd.concat([load(root, name) for name in ('replay', 'refitted')])
    for (pool, noise, k), g in data.groupby(['pool', 'noise', 'k']):
        def matrix(key):
            return g.pivot(index='seed', columns='policy', values=key)
        j, x, gap = matrix('last'), matrix('x'), matrix('gap')
        for name in j:
            yield dict(pool=pool, noise=noise, k=k, other=name, last=j[name].mean(),
                       gap=gap[name].mean(), changed=sum(x.AP != x[name]),
                       **compare(j[name]-j.AP))


def tables(root, dest):
    export(dest, 'control', list(control(root)))
    export(dest, 'flights', list(flights(root)))
    cal = load(root, 'calibration')
    rows = [dict(angle=a, method=m, frequency=g.frequency.mean(), harm=g.harm.mean(),
                 both=g.both.mean(), **compare(g.against_ignored))
            for (a, m), g in cal.groupby(['angle', 'policy'])]
    export(dest, 'robustness', rows)
    p = load(root, 'prediction')
    export(dest, 'accuracy', [dict(noise=noise, channel=ch, n=len(g), mae=g.error.mean(),
           mean_sd=g.sd.mean(), coverage=g.covered.mean(), nll=g.logloss.mean())
           for (noise, ch), g in p.groupby(['noise', 'channel'])])
    data = load(root, 'screen').drop_duplicates(['pool', 'seed'])
    timings = load(root, 'timings')
    stages = load(root, 'staged')
    records = []
    for pool, g in data.groupby('pool'):
        sec = timings[timings.pool == pool].groupby('method').seconds.sum()
        t = stages[stages.pool == pool]
        records.append(dict(pool=pool, cases=len(g), designs=g.n.sum(), survivors=g.retained.sum(),
            first_stage=t.survivors.sum(), integrated=t.integrated.sum(), unique=sum(t.integrated == 0),
            agreement=sum(g.selected == g.numerical), full=sec.full, filtered=sec.filtered,
            staged=t.seconds.sum()))
    export(dest, 'effort', records)


if __name__ == '__main__':
    tables(Path(sys.argv[1]), Path(sys.argv[1]))
