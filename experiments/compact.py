"""Matched-information pilots for the compact mechanism model."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
import sys

import numpy as np

from aacbo import Config, Graph, Known, Learned, Optimizer, Space
from examples.effects_otter import effects_graph
from examples.grid_v08 import OUT, MISSIONS, GRID, PACKS, SPEED, CLIMB, row
from examples.otter import problem
from examples.pilot import init

SEEDS = range(1500,1524)
MODES = ("isolated","private","shared","grouped","equal","binary","scalar","compact")
SOFTWARE = ("common","offset","changed","local")


def controls(base, mode, common):
    def policy(n):
        if mode == "grouped":
            return "shared" if n.name in common else "isolated"
        return mode
    nodes = {k:Learned.mechanism(k,n.parents,policy=policy(n), scales=n.scales,
                                mean=n.mean,sd=n.sd) for k,n in base.specs.items()}
    paths = {b:[nodes.get(n.name,n) for n in path] for b,path in base.paths.items()}
    return Graph(base.space, paths, base.objective, base.constraints)


def process(label):
    """Software control: different knobs, one common load and a measured loss."""
    u = tuple(np.linspace(0.,1.,24).tolist())
    space = Space({"direct":dict(setting=u),
                   "geared":dict(rate=tuple(np.linspace(0.,1.,12).tolist()),gear=(1.,2.))})
    paths = {}
    for b in space.branches:
        x = (Known("x",("setting",),lambda s:s) if b=="direct" else
             Known("x",("rate","gear"),lambda r,g:(r+g-1)/2))
        paths[b] = [x,Learned.mechanism("work",("x",)),Learned.mechanism("loss",("x",)),
                    Known("cost",("work","loss"),lambda w,l:w+l),
                    Known("capacity",("x",),lambda t:t-.95)]
    g = Graph(space,paths,"cost",{"capacity":1.})
    points = space.pool(np.random.default_rng(42),1,set())
    bank = []
    for p in points:
        b = p["branch"]
        x = p["setting"] if b=="direct" else (p["rate"]+p["gear"]-1)/2
        work = 2+.6*np.cos(2*np.pi*x)+.22*np.sin(4*np.pi*x)
        loss = .5+.25*x
        if b=="geared":
            loss += {"common":0., "offset":-.25, "changed":.35*np.cos(3*np.pi*x),
                     "local":-1.6*np.exp(-.5*((x-.81)/.045)**2)}[label]
        bank.append(dict(values=dict(work=float(work),loss=float(loss))))
    return g, points, bank, {"work"}


@lru_cache(None)
def case(label):
    if label in SOFTWARE:
        return process(label)
    if label in MISSIONS:
        base = problem("private",grid=True,domain=(PACKS.items(),SPEED,CLIMB))
        return base, GRID, [row(label,i) for i in range(len(GRID))], {"terminal","throttle_excess"}
    raise ValueError(label)


@lru_cache(None)
def setup(label):
    base, points, bank, common = case(label)
    lookup = {base.space.key(p):i for i,p in enumerate(points)}
    assert len(lookup)==len(points)
    obs = {i:base.observed(points[i],r["values"]) for i,r in enumerate(bank) if "values" in r}
    valid = {i:o[base.objective] for i,o in obs.items() if all(o[k]<=0 for k in base.constraints)}
    graphs = {m:controls(base,m,common) for m in MODES}
    if label in MISSIONS:
        graphs["expert"] = effects_graph(base,label,"terms")
    return graphs, lookup, obs, valid


def score(g, points, obs, valid, history, seed, train):
    post = g.fit(history,256,seed)
    rows = []
    for b in g.paths:
        ids = [i for i in obs if i not in train and points[i]["branch"]==b]
        samples = post.sample([points[i] for i in ids])
        obj = samples[g.objective]
        y = np.array([obs[i][g.objective] for i in ids])
        lo,hi = np.quantile(obj,[.05,.95],axis=1)
        p = np.logical_and.reduce([samples[k]<=0 for k in g.constraints]).mean(axis=1)
        rows.extend(np.column_stack((abs(obj.mean(axis=1)-y),(lo<=y)&(y<=hi),hi-lo,
                                     (p-[i in valid for i in ids])**2)))
    return dict(zip(("mae","coverage","width","brier"),np.mean(rows,axis=0).tolist()))


def run(job):
    label, seed = job
    base, points, bank, _ = case(label)
    graphs, lookup, obs, valid = setup(label)
    cfg = Config(seed=seed,initial=4,budget=12,draws=128,refine=0)
    best = min(valid.values())
    rng = np.random.default_rng(seed)
    train = [int(i) for b in base.paths for i in rng.choice(
        [i for i in obs if points[i]["branch"]==b],size=4,replace=False)]
    history = [dict(design=points[i],status="complete",values=bank[i]["values"]) for i in train]
    result = dict(label=label,seed=seed,train=train,optimum=best,feasible=len(valid),
                  failed=len(bank)-len(obs),runs={})
    for mode,g in graphs.items():
        opt = Optimizer(g,cfg,revision="v08")
        opt.run(lambda x,i:bank[lookup[g.space.key(x)]])
        ids = [lookup[g.space.key(r["design"])] for r in opt.history]
        if not result["runs"]:
            start = ids[:4]
        assert start==ids[:4] and len(set(ids))==12
        assert all(r["detail"]["candidates"]==len(points)-i for i,r in enumerate(opt.history))
        values = [valid.get(i) for i in ids]
        assert values==[r["objective"] if r["feasible"] else None for r in opt.history]
        hit = next((i for i,v in enumerate(values,1) if v is not None and v<=best+1e-9),13)
        record = dict(ids=ids,values=values,hit=hit,failures=sum(i not in obs for i in ids),
                      seconds=sum(r["selection_s"] for r in opt.history),
                      pred=score(g,points,obs,valid,history,seed,train))
        if mode=="compact":
            record["weights"] = [r["detail"]["structures"] for r in opt.history[4:]]
        result["runs"][mode] = record
    return result


if __name__ == "__main__":
    tasks = {"flight":MISSIONS,"software":SOFTWARE}[sys.argv[1]]
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for label in tasks:
            records = list(pool.map(run,product([label],SEEDS)))
            (OUT/f"{label}.json").write_text(json.dumps(records,allow_nan=False))
            print(label,"done",flush=True)
