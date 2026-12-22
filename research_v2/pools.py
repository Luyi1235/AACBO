"""Matched acquisition tests. Only the design of an unqueried candidate is passed to BO."""
import argparse
import json
from pathlib import Path
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from aacbo.search import acquisition
from .benchmark import MISSIONS, MECHANISMS, inputs, simulate, adapted
from .policy import PRIMARY, prepare, forecast
from .flight import C10, initial, save

METHODS = PRIMARY + ('R1','I1','K1','ARD','Features','Network','MixedBO')
A_SEEDS = (921000,922000,923000,924000,925000)
C_SEEDS = tuple(range(713000,723000,1000))


def archive(seed):
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        def get(s, m, i):
            return json.loads(z.read(f'seed_{s}/{m}_{i:02d}.json'))['row']
        return ([get(seed,'init',i) for i in range(1,13)],
                [get(s,'Random',i) for s in C_SEEDS for i in range(13,49)])


def records(case, km, h, seed, size=160):
    if case == 'archive':
        return archive(seed)
    def truth(x):
        return simulate(x, km, h, case)
    return list(map(truth, initial(seed))), list(map(truth, inputs(seed+100,size)))


def experiment(task, *, size=160, stop=24):
    case, km, h, seed, method = task
    rows, hidden = records(case, km, h, seed, size)
    remaining = list(range(len(hidden)))
    candidates = [r['design'] for r in hidden]
    assert len({tuple(sorted(r['design'].items())) for r in rows+hidden}) == len(rows)+len(hidden)
    outcomes = []
    for i in range(13,stop+1):
        start = time.monotonic()
        label = 'S1' if method=='P1' else method
        graph, hist, best = (prepare(label, rows) if case == 'archive'
                             else adapted(label, rows, km, h))
        diag = {}
        if method=='P1':
            from .profile import build
            graph, diag = build(graph,hist)
        post = graph.fit(hist,128,seed+i)
        points = [candidates[j] for j in remaining]
        scores = acquisition(graph, post, points, hist, best)
        choice = int(np.lexsort(scores.T[::-1])[-1])
        index = remaining.pop(choice)
        fc = forecast(post, points[choice], rows, best)
        if case != 'archive':
            # forecast() uses the C10 65% reporting offset. Only the displayed
            # SOC level changes. Scores and all feasibility events use reserve <= 0.
            fc['pred_soc'] += .50 - .65
        assert abs(fc['utility']*fc['usability'] - scores[choice,0]) < 1.e-7
        seconds = time.monotonic()-start
        row = hidden[index]
        rows.append(row)
        outcomes.append(dict(step=i,index=index,J=row['objective'],feasible=row['feasible'],
                             status=row['status'],forecast=fc, seconds=seconds,**diag))
    optimum = min((r['objective'] for r in rows[:12]+hidden if r['feasible']), default=None)
    return dict(case=case,km=km,height=h,seed=seed,method=method,optimum=optimum,
                init=[r['objective'] if r['feasible'] else None for r in rows[:12]], trace=outcomes)


def tasks(suite):
    if suite == 'archive':
        return [('archive',102,750,s,m) for s in C_SEEDS for m in METHODS]
    return [(case,k,h,s,m) for case in MECHANISMS for k,h in MISSIONS for s in A_SEEDS for m in METHODS]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('directory',type=Path)
    ap.add_argument('--workers',type=int,default=2)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for suite in ['archive','synthetic']:
            jobs = tasks(suite)
            results = []
            for i, result in enumerate(pool.map(experiment,jobs),1):
                results.append(result)
                if i % len(METHODS) == 0:
                    print(suite,i,len(jobs),flush=True)
            save(args.directory/(suite+'.json'), results)
