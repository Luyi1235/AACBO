"""Filter by conditional pair bounds before integrating the full trace."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from research_v2.report import export
from research_v5.value import gain
from .competition import bounds, future
from .flight import sparse_integral, law
from .replay import C_SEEDS, repeated, load


def shortlist(table, tol=1.e-10):
    cut = max(r['lower'] for r in table)
    return [i for i, r in enumerate(table) if r['upper']+tol >= cut]


def search(e, k=40, l=13, order=15, diagnostics=False):
    """All first designs, two ordinary reports, then two extra channels."""
    tab = []
    for x in range(e.n):
        f, _ = future(e, x, k, l)
        r = bounds(f)
        # Reference loose bounds, with and without the first Hermite coefficient.
        if diagnostics:
            r['first_upper'] = bounds(f, 1)['upper']
            q = f.ordinary()
            r['sum_upper'] = float(f.w@(f.first+np.minimum(f.b, q.sum(axis=1))))
        tab.append(r)
    survivors = shortlist(tab)
    for x in survivors:
        f, _ = future(e, x, k, l)
        tab[x]['score'] = sparse_integral(f, order)
    winner = max(survivors, key=lambda x: tab[x]['score'])
    return winner, tab


def independent(e, x, seed, power=15):
    """Independent four-dimensional draws. No conditional tensor quadrature."""
    I = e.indices(x, 3)
    L = np.linalg.cholesky(e.cov[np.ix_(I, I)])
    y = np.delete(np.arange(e.n), x)
    A = np.linalg.solve(L, e.cov[np.ix_(I, y)]).T
    z = ndtri(qmc.Sobol(4, scramble=True, seed=seed).random_base2(power))
    j = e.mean[x]+z[:, 0]*L[0, 0]
    b = np.where(j <= e.cap[x], np.clip(j, 0., e.best), e.best)
    val = []
    for rank in (2, 4):
        sd = np.sqrt(np.maximum(e.cov.diagonal()[y]-np.sum(A[:, :rank]**2, axis=1), 0.))
        m = e.mean[y]+z[:, :rank]@A[:, :rank].T
        val.append(gain(m, sd, e.cap[y], b[:, None]))
    q, g = val
    inc = g.max(axis=1)-g[np.arange(len(z)), q.argmax(axis=1)]
    base = np.mean(e.best-b+q.max(axis=1))
    return base, base+inc.mean()


def run(job):
    seed, group = job
    hist, pool = load(seed, group)
    e, meta = law(hist, [r['row']['design'] for _, r in pool])
    x, tab = search(e, diagnostics=True)
    ordinary = int(np.argmax([r['base'] for r in tab]))
    threshold = max(r['lower'] for r in tab)
    active = sorted(set(shortlist(tab)+[ordinary]))
    out = []
    for i in active:
        checks = np.array([independent(e, i, seed+t) for t in (210, 310, 410, 510)])
        out.append(dict(x=i, base=checks[:, 0].mean(), full=checks[:, 1].mean(),
                        se=checks[:, 1].std(ddof=1)/2,
                        **{'q'+str(j):v for j, v in enumerate(checks[:, 1])}))
    return [dict(seed=seed, pool='random' if group is None else 'repeat', n=e.n,
                 selected=x, ordinary=ordinary, retained=len(shortlist(tab)),
                 sum_kept=sum(r['sum_upper']+1.e-10 >= tab[ordinary]['base'] for r in tab),
                 degree1_kept=sum(r['first_upper']+1.e-10 >= threshold for r in tab),
                 numerical=max(out, key=lambda r:r['full'])['x'], **r) for r in out]


def cascade(e, k=40, l=13, order=15):
    """One term for everyone, six for survivors, quadrature only to break overlaps."""
    def describe(x, degree):
        return bounds(future(e, x, k, l)[0], degree)
    tab = [describe(x, 1) for x in range(e.n)]
    stage = shortlist(tab)
    if len(stage) == 1:
        return stage[0], 1, 0
    for x in stage:
        tab[x] = describe(x, 6)
    active = shortlist(tab)
    if len(active) == 1:
        return active[0], len(stage), 0
    winner = max(active, key=lambda x:sparse_integral(future(e, x, k, l)[0], order))
    return winner, len(stage), len(active)


if __name__ == '__main__':
    groups = (None, repeated())
    with ProcessPoolExecutor(int(sys.argv[2])) as proc:
        rows = proc.map(run, [(s, g) for s in C_SEEDS for g in groups])
        export(Path(sys.argv[1]), 'screen', [r for seq in rows for r in seq])
