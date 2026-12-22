from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from .menu import choose
from .problems import instance
from research_v2.report import export

METHODS = ('field','work','incumbent','lower','mean','ei','width','trace','minimax')
CASES = ('hanger','hanger_sides','heat','heat_ends')


def search(menu, host, method, k=16, exponent=0.):
    state = menu.start()
    out = []
    for i in range(menu.F.shape[1]+2):
        x = choose(state,method,k,exponent)
        if x is None:
            break
        l, G = state.table()
        obs = host(menu.F[x])
        state = state.observe(x,obs)
        bound, new = state.table()
        out.append(dict(policy=method, step=i+1, x=x, pred_low=l[x], pred_high=l[x]+G[x,x],
            objective=state.values[-1], best=state.best, low=bound.min(), rank=state.n,
            contenders=int(np.sum(bound < state.best-1e-9))))
    else:
        raise RuntimeError('Exceeded the finite identification bound')
    return out


def run(job):
    case, seed, scale, contrast, methods, order = job
    m,h,_ = instance(case,seed,scale,contrast)
    paths = [search(m,h,method,order) for method in methods]
    truth = h.audit_only()
    costs = m.offset+np.sum((m.F@truth)*m.F,axis=1)
    if min(np.linalg.eigvalsh(truth-m.L)) < -1e-9 or min(np.linalg.eigvalsh(m.U-truth)) < -1e-9:
        raise ValueError('Host violates the public material bounds')
    out = []
    for trajectory in paths:
        np.testing.assert_allclose(trajectory[-1]['best'],costs.min(),rtol=1e-8,atol=1e-10)
        for r in trajectory:
            assert r['low'] <= costs.min()+1.e-8 and abs(costs[r['x']]-r['objective']) < 1.e-8
            out.append(dict(case=case, seed=seed, scale=scale, contrast=contrast, order=order,
                            optimum=costs.min(), winner=costs.argmin(), **r))
    return out


def save(path, jobs, workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(run,jobs) for r in batch]
    export(path.parent,path.stem,rows)


if __name__=='__main__':
    save(Path(sys.argv[1]),[(c,s,1,.65,METHODS,12) for c in CASES
                            for s in range(310000,310008)],int(sys.argv[2]))
