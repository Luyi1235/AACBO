"""Can even perfect measurements of both *prospective* slopes displace JW?"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from research_v2.report import export
from .competition import future, bounds
from .flight import law, sparse_integral
from .replay import C_SEEDS, load, repeated


def perfect(e, meta):
    v = e.cov.copy()
    ids = np.arange(2*e.n, 4*e.n)
    v[ids, ids] -= np.r_[meta['va'], meta['vp']]
    return e._replace(cov=v)


def screen(job):
    seed, group = job
    hist, pool = load(seed, group)
    e, meta = law(hist, [r['row']['design'] for _, r in pool])
    oracle = perfect(e, meta)
    rows = []
    for i in range(e.n):
        f, _ = future(oracle, i, 40, 13)
        rows.append(dict(pool='random' if group is None else 'repeat', seed=seed,
                         x=i, **bounds(f)))
    j = int(np.argmax([r['base'] for r in rows]))
    threshold = rows[j]['base']
    for r in rows:
        i = r['x']
        status = ('reference' if i == j else 'excluded' if r['upper']+1e-10 < threshold
                  else 'possible' if r['lower'] > threshold+1e-10 else 'unresolved')
        r.update(reference=j, threshold=threshold, status=status)
        if status != 'excluded':
            f, _ = future(oracle, i, 40, 13)
            r.update(est15=sparse_integral(f, 15), est25=sparse_integral(f, 25))
    return rows


if __name__ == '__main__':
    groups = (None, repeated())
    with ProcessPoolExecutor(int(sys.argv[2])) as proc:
        rows = proc.map(screen, [(s, g) for s in C_SEEDS for g in groups])
        export(Path(sys.argv[1]), 'ceiling', [r for seq in rows for r in seq])
