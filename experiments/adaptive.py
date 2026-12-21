"""Held-out calibration, matched prediction splits and sequential replay."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
import sys

import numpy as np

from aacbo import Config, Optimizer
from examples.grid_v07 import OUT, MISSIONS, GRID, PACKS, SPEED, CLIMB, response
from examples.adaptive_otter import MODES, adaptive_graph
from examples.otter import problem
from examples.pilot import case, init
from experiments.effects import DEV, key, design

SEEDS = range(1100,1124)


@lru_cache(None)
def data(km):
    if km in DEV:
        return case(str(km), "private")
    if km in (98,106):
        from experiments.effects import archive, graph as previous
        return previous(km, "private"), archive(km), 4, 12
    if km not in MISSIONS:
        raise ValueError(km)
    base = problem("private", grid=True, domain=(PACKS.items(), SPEED, CLIMB))
    return base, {key(x):response(km,i) for i,x in enumerate(GRID)}, 4, 12


@lru_cache(None)
def graph(km, mode, scale):
    return adaptive_graph(data(km)[0], km, mode, scale)


def splits(km, seed):
    base, bank, *_ = data(km)
    rng = np.random.default_rng(seed)
    branches = [[k for k,r in bank.items() if k[0]==b and "values" in r] for b in base.paths]
    for keys in branches:
        rng.shuffle(keys)
    for n in (2,4,6):
        yield [k for keys in branches for k in keys[:n]]


def history(km, train):
    bank = data(km)[1]
    return [dict(design=design(k), status="complete", values=bank[k]["values"]) for k in train]


def predict(km, seed, train, mode, scale, dev=False):
    g = graph(km, mode, scale)
    bank = data(km)[1]
    post = g.fit(history(km, train), 256, seed)
    metrics = []
    for b in g.paths:
        test = [k for k,r in bank.items() if k[0]==b and k not in train and "values" in r]
        samples = post.sample([design(k) for k in test])
        obs = [g.observed(design(k), bank[k]["values"]) for k in test]
        y = np.array([o["energy"] for o in obs])
        draws = samples["energy"]
        mu = draws.mean(axis=1)
        lo,hi = np.quantile(draws,[.05,.95],axis=1)
        if dev:
            metrics.extend(abs(y-mu)/np.maximum(np.where(y<mu,mu-lo,hi-mu),1e-9))
            continue
        p = np.logical_and.reduce([samples[k]<=0 for k in g.constraints]).mean(axis=1)
        ok = [all(o[k]<=0 for k in g.constraints) for o in obs]
        score = hi-lo+20*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
        metrics.extend(np.column_stack((abs(y-mu),(lo<=y)&(y<=hi),hi-lo,score,(p-ok)**2)))
    if dev:
        return metrics
    return dict(zip(("mae","coverage","width","interval_score","brier"),
                    np.mean(metrics,axis=0).tolist()))


def calibrate():
    init()
    ratios = {km:[r for s in range(900,912) for t in splits(km,s)
                  for r in predict(km,s,t,"adaptive",1.,True)] for km in DEV}
    scale = float(np.quantile([r for vals in ratios.values() for r in vals],.9))
    result = dict(scale=scale, by_km={k:float(np.quantile(v,.9)) for k,v in ratios.items()},
                  count=sum(map(len,ratios.values())))
    print(result)
    (OUT/"calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def run_one(job):
    km, seed, scale = job
    base, bank, *_ = data(km)
    feasible = {}
    for k,r in bank.items():
        if "values" in r:
            obs = base.observed(design(k), r["values"])
            if all(obs[n]<=0 for n in base.constraints):
                feasible[k] = obs["energy"]
    best = min(feasible.values())
    folds = list(splits(km, seed))
    row = dict(km=km, seed=seed, optimum=best, feasible=len(feasible), train=folds, runs={})
    cfg = Config(seed=seed, initial=4, budget=12, refine=0, draws=128)
    for mode in MODES:
        opt = Optimizer(graph(km,mode,scale), cfg, revision="v07")
        opt.run(lambda x,i:bank[key(x)])
        keys = [key(r["design"]) for r in opt.history]
        if not row["runs"]:
            start = keys[:4]
        assert keys[:4] == start and len(set(keys)) == 12
        assert all(r["detail"]["candidates"] == len(bank)-i for i,r in enumerate(opt.history))
        vals = [feasible.get(k) for k in keys]
        assert vals == [r["objective"] if r["feasible"] else None for r in opt.history]
        hit = next((i for i,v in enumerate(vals,1) if v is not None and v <= best+1e-9),13)
        run = dict(keys=keys, values=vals, hit=hit,
                   pred=[predict(km,seed,t,mode,scale) for t in folds])
        if mode in ("adaptive","calibrated"):
            run["structures"] = [r["detail"]["structures"] for r in opt.history[4:]]
        row["runs"][mode] = run
    return row


def check():
    scale = json.loads((OUT/"calibration.json").read_text())["scale"]
    jobs = [(km,s,scale) for km,s in product(MISSIONS,SEEDS)]
    with ProcessPoolExecutor(4, initializer=init) as pool:
        rows = list(pool.map(run_one, jobs))
    (OUT/"check.json").write_text(json.dumps(rows, allow_nan=False))
    print(len(rows), "blocks")


if __name__ == "__main__":
    {"calibrate":calibrate,"check":check}[sys.argv[1]]()
