"""Paired v0.9 replay using only completed development archives."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from itertools import product
import json

import numpy as np

from aacbo import Config, EffectFamily, Graph, Learned, Optimizer
from examples import grid_v06, grid_v07, grid_v08
from examples.adaptive_otter import adaptive_graph
from examples.otter import ROOT, problem
from examples.pilot import init
from examples.trend_otter import trend_graph
from experiments.compact import controls, score

OUT = ROOT/"results/framework_v09"
GRIDS = (grid_v08, grid_v06, grid_v07)
MISSIONS = tuple(km for grid in GRIDS for km in grid.MISSIONS)
SEEDS = range(1500,1524)
MODES = ("v07","v08","private","shared","grouped","equal","binary","linear","flat_kernel","adaptive")


def align(g):
    """Reserve a common Sobol coordinate for each node even for fixed v0.7 nodes."""
    def node(n):
        if isinstance(n,Learned) and not isinstance(n.effects,EffectFamily):
            return replace(n,effects=EffectFamily(("fixed",),(n.effects,),(1.,)))
        return n
    return Graph(g.space,{b:[node(n) for n in path] for b,path in g.paths.items()},
                 g.objective,g.constraints)


@lru_cache(None)
def setup(km):
    grid = next(g for g in GRIDS if km in g.MISSIONS)
    base = problem("private",grid=True,domain=(grid.PACKS.items(),grid.SPEED,grid.CLIMB))
    points = grid.GRID
    read = grid.row if grid is grid_v08 else grid.response
    bank = [read(km,i) for i in range(len(points))]
    lookup = {base.space.key(p):i for i,p in enumerate(points)}
    obs = {i:base.observed(points[i],r["values"]) for i,r in enumerate(bank) if "values" in r}
    valid = {i:o["energy"] for i,o in obs.items() if all(o[k]<=0 for k in base.constraints)}
    graphs = {"v07":align(adaptive_graph(base,km,"adaptive")),
              "v08":controls(base,"compact",set())}
    graphs.update({m:trend_graph(base,km,m) for m in MODES[2:]})
    # Preserve each DAG's topological path, align only the random-coordinate map.
    order = list(graphs["v07"].specs)
    for g in graphs.values():
        assert set(g.specs)==set(order)
        g.specs = {k:g.specs[k] for k in order}
    return graphs,points,bank,lookup,obs,valid


def run(job):
    km,seed = job
    graphs,points,bank,lookup,obs,valid = setup(km)
    cfg = Config(seed=seed,initial=4,budget=12,draws=128,refine=0)
    rng = np.random.default_rng(seed)
    train = [int(i) for b in ("nmc","lfp") for i in rng.choice(
        [i for i in obs if points[i]["branch"]==b],size=4,replace=False)]
    history = [dict(design=points[i],status="complete",values=bank[i]["values"]) for i in train]
    best = min(valid.values())
    result = dict(km=km,seed=seed,train=train,optimum=best,feasible=len(valid),runs={})
    for mode,g in graphs.items():
        opt = Optimizer(g,cfg,revision="trend09")
        opt.run(lambda x,i:bank[lookup[g.space.key(x)]])
        ids = [lookup[g.space.key(r["design"])] for r in opt.history]
        if not result["runs"]:
            start = ids[:4]
        assert start==ids[:4] and len(set(ids))==12
        assert all(r["detail"]["candidates"]==len(points)-i for i,r in enumerate(opt.history))
        values = [valid.get(i) for i in ids]
        assert values==[r["objective"] if r["feasible"] else None for r in opt.history]
        hit = next((i for i,v in enumerate(values,1) if v is not None and v<=best+1e-9),13)
        r = dict(ids=ids,values=values,hit=hit,pred=score(g,points,obs,valid,history,seed,train))
        if mode=="adaptive":
            r["weights"] = [a["detail"]["structures"] for a in opt.history[4:]]
        result["runs"][mode] = r
    return result


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for km in MISSIONS:
            records = list(pool.map(run,product([km],SEEDS)))
            (OUT/f"{km}.json").write_text(json.dumps(records,allow_nan=False))
            print(km,"done",flush=True)
