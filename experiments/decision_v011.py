"""Offline decision diagnostics; synthetic development grids only."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from experiments.launch_v010 import bind

if __name__ == "__main__":
    bind("v0.11 decision")

import numpy as np
from aacbo import Config
from aacbo import Graph
from aacbo.search import select
from experiments.validate_v011 import OUT, SEEDS, TASKS, data, graph_for, limit, read, write

DEST = OUT/"decision"
MODES = ("binary","no_offset","no_private","no_residual")


def evaluate(job, simple=False):
    label,seed,fraction = job
    runs = read(OUT/"stage2"/label/f"{seed}.json")["runs"]
    _,pts,bank,lookup,_,valid = data(label)
    best = min(valid.values())
    cfg = Config(seed=seed,initial=4,budget=12,draws=128,refine=0,strata_limit=84)
    initial = runs["guard"]["ids"][:4]
    def record(i):
        return dict(design=pts[i],values=bank[i]["values"],status="complete",
                    feasible=i in valid,objective=valid.get(i))
    def choice(g,ids):
        incumbent = min((valid[i] for i in ids if i in valid),default=None)
        p,detail = select(g,[record(i) for i in ids],incumbent,cfg)
        return lookup[g.space.key(p)],detail
    out = dict(label=label,seed=seed)
    for mode in ("guard","shared","private"):
        r = runs[mode]
        out[mode] = dict(hit=r["within"],exact=r["exact"],ids=r["ids"])
    if abs(TASKS[label][1])==5 or simple:
        for mode in (("trend_pair","no_private") if simple else MODES):
            g = graph_for(label,"no_private" if mode=="trend_pair" else mode,fraction)
            if mode=="trend_pair":
                t = g.specs["terminal"]
                f = t.effects
                t = replace(t,effects=replace(f,names=f.names[::2],options=f.options[::2],prior=(.5,.5)))
                g = Graph(g.space,{b:[t if n.name=="terminal" else n for n in path]
                                   for b,path in g.paths.items()},g.objective,g.constraints)
            ids = initial.copy()
            while len(ids)<12 and not any(valid.get(i,np.inf)<=best*1.005+1e-9 for i in ids):
                i,_ = choice(g,ids)
                assert i not in ids
                ids.append(i)
            hit = next((n for n,i in enumerate(ids,1) if valid.get(i,np.inf)<=best*1.005+1e-9),13)
            out[mode] = dict(hit=hit,ids=ids)
    out["weights"] = runs["guard"]["weights"]
    return out


def replay(job):
    label,seed,fraction = job
    runs = read(OUT/"stage2"/label/f"{seed}.json")["runs"]
    _,pts,bank,lookup,obs,valid = data(label)
    best = min(valid.values())
    start = runs["guard"]["ids"][:4]
    assert start==runs["shared"]["ids"][:4]
    hist = [dict(design=pts[i],values=bank[i]["values"],status="complete",
                 feasible=i in valid,objective=valid.get(i)) for i in start]
    inc = min((valid[i] for i in start if i in valid),default=None)
    cfg = Config(seed=seed,initial=4,budget=12,draws=128,refine=0,strata_limit=84)
    a,b = [graph_for(label,m,fraction) for m in ("guard","shared")]
    c = Graph(b.space,{k:[a.specs["terminal"] if n.name=="terminal" else n for n in path]
                       for k,path in b.paths.items()},b.objective,b.constraints)
    result = dict(label=label,seed=seed,early=runs["guard"]["within"]<=4,
                  feasible=inc is not None)
    for mode,g in zip(("guard","shared","swap"),(a,b,c)):
        point,_ = select(g,hist,inc,cfg)
        j = lookup[g.space.key(point)]
        if mode in runs:
            assert j==runs[mode]["ids"][4]
        d = result[mode] = dict(j=j,hit=valid.get(j,np.inf)<=best*1.005+1e-9,
                                regret=valid[j]-best if j in valid else None)
        if mode=="swap":
            continue
        m = g.fit(hist,128,seed).models["terminal"]
        err = {}
        for branch in g.space.branches:
            ids = [i for i,p in enumerate(pts) if p["branch"]==branch and i not in start]
            x = np.array([[obs[i][k] for k in m.spec.parents] for i in ids])
            pred = m.weights@np.array([comp.project(x,branch)[0] for comp in m.components])
            err.update({i:abs(float(v)-obs[i]["terminal"]) for i,v in zip(ids,pred)})
        near = [v for i,v in err.items() if valid.get(i,np.inf)<=best*1.005+1e-9]
        d.update(mae=float(np.mean(list(err.values()))),near=float(np.mean(near)) if near else None,
                 chosen=err[j],speed=point["speed"],branch=point["branch"])
    return result


def run(fn,name):
    fraction = read(OUT/"manifest.json")["historical"]["fraction"]
    jobs = [(k,s,fraction) for k in TASKS if k!="same" for s in SEEDS]
    with ProcessPoolExecutor(2,initializer=limit) as pool:
        rows = list(pool.map(fn,jobs))
    write(DEST/f"{name}.json",rows)
    print(name,len(rows))


if __name__=="__main__":
    import sys
    if "replay" in sys.argv:
        run(replay,"replay")
    elif "simple" in sys.argv:
        from functools import partial
        run(partial(evaluate,simple=True),"simple")
    else:
        run(evaluate,"ablation")
