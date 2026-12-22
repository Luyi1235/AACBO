"""Design oracle and action-only replay audit for the two added supports."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .coupled import system, choose, physical
from .study import export, CASES


def run(job):
    c,s,scale,contrast,methods,samples = job
    m,h,_ = system(c,s,scale,contrast)
    paid = {}
    def solve(i):
        if i not in paid:
            paid[i] = physical(h,m,i)
        return paid[i]
    rows = []
    ids = np.arange(len(m.H))
    for method in methods:
        state = m.start()
        for step in range(1,len(m.p)+3):
            x = choose(state,method,1000000+s*100+step,samples)
            if x is None:
                break
            state = state.observe(x,solve(x))
            bound = (m.inverse(state.hi,ids)@m.p)@m.p
            rows.append(dict(case=c,seed=s,scale=scale,contrast=contrast,samples=samples,
                            policy=method,step=step,x=x,best=state.best,objective=state.values[-1],
                            rank=state.factor().shape[1],low=bound.min(),
                            contenders=int(np.sum(bound < state.best-1e-10))))
        else:
            raise RuntimeError('Exceeded rank bound')
    # Independent host condensation only after every decision is committed.
    trueK = np.linalg.inv(h.audit_only())
    costs = (m.inverse(trueK,ids)@m.p)@m.p
    for row in rows:
        row.update(optimum=costs.min(),winner=costs.argmin())
        if abs(row['objective']-costs[row['x']])>1e-9 or row['low']>costs.min()+1e-9:
            raise ValueError('Bad transfer or bound')
        if not row['contenders'] and row['best'] > costs.min()+1e-9:
            raise ValueError('Premature termination')
    return rows


def save(file, jobs, workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(run,jobs) for r in batch]
    export(file.parent,file.stem,rows)


if __name__ == '__main__':
    methods = ['gap','count','lower','mean','ei','nominal','width','blind','identify','naive','max']
    jobs = [(c,s,1,.65,methods,16) for c in CASES for s in range(310000,310008)]
    save(Path(sys.argv[1]),jobs,int(sys.argv[2]))
