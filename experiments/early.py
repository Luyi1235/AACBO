"""Matched early decisions on archived flights. No new MDA calls."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import json

import numpy as np

from aacbo import Config, Graph, Known, Optimizer
from examples.otter import problem
from examples.trend_otter import trend_graph
from aacbo.search import acquisition, select
from experiments.compact import score
from experiments.trend import GRIDS, MISSIONS, OUT as ARCHIVE, SEEDS, init, setup

OUT = ARCHIVE.parent/"early_prior"


def terminal_graph(base, source, spec):
    """Swap only the terminal mechanism; its inputs use the source coordinates."""
    def path(nodes, other):
        extra = [Known("t_"+n.name, tuple("t_"+p if p in spec.parents else p for p in n.parents), n.fn)
                 for n in other if n.name in spec.parents]
        terminal = replace(spec, parents=tuple("t_"+p for p in spec.parents))
        return extra+[terminal if n.name=="terminal" else n for n in nodes]
    return Graph(base.space,{b:path(nodes, source.paths[b]) for b,nodes in base.paths.items()},
                 base.objective,base.constraints)


def ablations(old, new, points):
    a,b = (g.specs["terminal"] for g in (old,new))
    def matrix(g):
        # Basis change uses design coordinates only, never archived responses.
        return np.array([[1.,*[x[k] for k in a.parents]] for p in points
                         for x in [g.observed(p,dict.fromkeys(g.specs,0.))]])
    x,y = matrix(new),matrix(old)
    change = np.linalg.lstsq(x,y,rcond=None)[0]
    np.testing.assert_allclose(x@change,y,atol=1e-11)
    mean = np.array(a.effects.options[0].mean)
    def centered(spec, mu):
        f = spec.effects
        return replace(spec,effects=replace(f,options=tuple(replace(e,mean=tuple(mu)) for e in f.options)))
    def old_mean(terms):
        return terminal_graph(new,new,centered(b,change@(mean*np.array(terms))))
    # Keep v0.9's three hypotheses and absolute private intercept scale.
    overlap = 1.-b.sd**2*b.nugget/a.effects.options[0].sd[0]**2
    options = tuple(replace(a.effects.options[0],share=(overlap,*e.share[1:]) if h=="offset"
                            else e.share,residual_share=e.residual_share)
                    for h,e in zip(b.effects.names,b.effects.options))
    cov = replace(a,effects=replace(b.effects,options=options))
    residual = replace(b,sd=a.sd,nugget=a.nugget)
    return dict(mean07=old_mean([1]*6), intercept07=old_mean([1,0,0,0,0,0]),
                shape07=old_mean([0,1,1,1,1,1]), bend07=old_mean([0,0,0,1,1,0]),
                noise07=terminal_graph(new,new,residual),
                cov07=terminal_graph(new,old,centered(cov,np.zeros(6))),
                mean_cov07=terminal_graph(new,old,cov),
                terminal07=terminal_graph(new,old,a), other07=terminal_graph(old,new,b))


@lru_cache(None)
def cases(km, study):
    gs,pts,bank,lookup,obs,valid = setup(km)
    old,new = gs["v07"],gs["adaptive"]
    graphs = {"v07":old,"v09":new}
    if study=="diagnosis":
        graphs.update(ablations(old,new,pts))
    elif study in ("polar","anchored","controls","free","free_controls"):
        base = next(grid for grid in GRIDS if km in grid.MISSIONS)
        aircraft = problem("private",grid=True,domain=(base.PACKS.items(),base.SPEED,base.CLIMB))
        if study=="free":
            graphs = {"free":trend_graph(aircraft,km,basis="free")}
        elif study in ("controls","free_controls"):
            basis = "free" if study=="free_controls" else "corrected"
            graphs = {m:trend_graph(aircraft,km,m,basis=basis)
                      for m in ("private","shared","grouped","equal","binary")}
        else:
            for basis in (("polar",) if study=="polar" else ("anchored","corrected")):
                graphs[basis] = trend_graph(aircraft,km,basis=basis)
    else:
        raise ValueError(study)
    for g in graphs.values():
        g.specs = {k:g.specs[k] for k in old.specs}
    return graphs,pts,bank,lookup,obs,valid


def inspect_step(g, cfg, history, pts, lookup, obs, valid):
    """Recreate select() and observe the draws used for its actual ordering."""
    rng = np.random.default_rng([cfg.seed,len(history)])
    space = g.space
    seen = {space.key(r["design"]) for r in history}
    best = min((r for r in history if r["feasible"]),key=lambda r:r["objective"],default=None)
    counts = {b:sum(r["design"]["branch"]==b for r in history) for b in space.branches}
    points = space.pool(rng,cfg.pool,seen,limit=cfg.strata_limit,incumbent=best and best["design"],
                        cap=cfg.candidates,visits=counts)
    post = g.fit(history,cfg.draws,int(rng.integers(2**31)))
    ids = [lookup[space.key(p)] for p in points]
    assert len(set(ids))==len(pts)-len(history)
    samples = {}
    sample = post.sample
    def trace(batch):
        draws = sample(batch)
        for j,p in enumerate(batch):
            samples[lookup[space.key(p)]] = {k:v[j] for k,v in draws.items()}
        return draws
    post.sample = trace
    scores = acquisition(g,post,points,history,best and best["objective"])
    order = np.lexsort(scores.T[::-1])[::-1]
    target = min(valid,key=valid.get)
    def metrics(i):
        s = samples[i]
        p = np.logical_and.reduce([s[k]<=0 for k in g.constraints]).mean()
        return [abs(s["terminal"].mean()-obs[i]["terminal"]),s["terminal"].std(),
                abs(s["energy"].mean()-obs[i]["energy"]),s["energy"].std(),p,(p-(i in valid))**2]
    chosen = ids[order[0]]
    return dict(chosen=chosen,feasible=chosen in valid,improving=bool(best),
                rank=[ids[j] for j in order].index(target)+1 if target in samples else None,
                optimum=metrics(target) if target in samples else None,
                average=np.mean([metrics(i) for i in ids],axis=0).tolist(),
                selected=metrics(chosen),score=float(scores[order[0],0]))


def run(job):
    study,r = job
    km,seed = r["km"],r["seed"]
    graphs,pts,bank,lookup,obs,valid = cases(km,study)
    cfg = Config(seed=seed,initial=4,budget=6 if study=="diagnosis" else 12,draws=128,refine=0)
    ref = r["runs"]["adaptive"]
    result = dict(km=km,seed=seed,optimum=r["optimum"],runs={})
    def history(ids):
        return [dict(design=pts[i],status="complete",values=bank[i]["values"],feasible=i in valid,
                     objective=obs[i]["energy"]) for i in ids]
    fixed = history(ref["ids"][:5])
    for mode,g in graphs.items():
        steps = [inspect_step(g,cfg,fixed[:n],pts,lookup,obs,valid) for n in (4,5)]
        if study=="diagnosis":
            ids = ref["ids"][:4]+[steps[0]["chosen"]]
            if ids==ref["ids"][:5]:
                ids.append(steps[1]["chosen"])
            else:
                incumbent = min((valid[i] for i in ids if i in valid),default=None)
                point,_ = select(g,history(ids),incumbent,cfg)
                ids.append(lookup[g.space.key(point)])
        else:
            opt = Optimizer(g,cfg,revision=study)
            opt.run(lambda x,i:bank[lookup[g.space.key(x)]])
            ids = [lookup[g.space.key(a["design"])] for a in opt.history]
        assert ids[:4]==ref["ids"][:4] and len(set(ids))==cfg.budget
        assert ids[4]==steps[0]["chosen"]
        if ids[:5]==ref["ids"][:5]:
            assert ids[5]==steps[1]["chosen"]
        if mode in ("v07","v09"):
            assert ids==r["runs"]["v07" if mode=="v07" else "adaptive"]["ids"][:cfg.budget]
        values = [valid.get(i) for i in ids]
        hit = next((j for j,v in enumerate(values,1) if v is not None and v<=r["optimum"]+1e-9),13)
        record = dict(ids=ids,values=values,hit=hit,fixed=steps)
        if study!="diagnosis":
            record["pred"] = score(g,pts,obs,valid,history(r["train"]),seed,r["train"])
        result["runs"][mode] = record
    return result


def replay(study,missions):
    folder = OUT/study
    folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for km in missions:
            rows = json.loads((ARCHIVE/f"{km}.json").read_text())
            assert [r["seed"] for r in rows]==list(SEEDS)
            data = list(pool.map(run,[(study,r) for r in rows]))
            (folder/f"{km}.json").write_text(json.dumps(data,allow_nan=False))
            print(study,km,{k:sum(r["runs"][k]["hit"]<=6 for r in data)
                            for k in data[0]["runs"]},flush=True)


if __name__=="__main__":
    import sys
    replay(sys.argv[1],tuple(map(int,sys.argv[2:])) or MISSIONS)
