"""Paired development replay: isolate the single shared-trend, private-residual GP."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path

if __name__ == "__main__":
    from experiments.launch_v010 import bind
    bind("residual-only")

from aacbo import Config, Graph, Optimizer
from experiments import route_transfer_v015 as air
from experiments import validate_mechanism_v017 as s17, validate_mechanism_v018 as s18
from experiments.validate_mechanism_v013 import read, write, _score, _worker_init

OUT = Path(__file__).resolve().parents[1]/"results"/"residual_only"
SUITES = {"air": (air.ROUTES,air.SEEDS), "v017": (s17.m.TASKS,s17.m.SEEDS),
          "v018": (s18.m.TASKS,s18.m.SEEDS)}


def terminal_variant(pair, fixed=False):
    spec = pair.specs["terminal"]
    f = spec.effects
    if f.names != ("shared","residual") or f.prior != (.5,.5):
        raise ValueError("Expected an equal-prior pair")
    common, residual = f.options
    if residual != replace(common,residual_share=0.) or not all(x==1 for x in residual.share):
        raise ValueError("Residual hypothesis must share all trend coefficients")
    family = (replace(f,update=False,evidence_power=None) if fixed else
              replace(f,names=("residual",),options=(residual,),prior=(1.,),evidence_power=None))
    node = replace(spec,effects=family)
    return Graph(pair.space,{b:[node if n.name=="terminal" else n for n in path]
                            for b,path in pair.paths.items()},pair.objective,pair.constraints)


@lru_cache(None)
def setup(suite,task):
    if suite=="air":
        _,pts,bank,lookup,_,valid,_,graphs,_ = air.route_data(task)
        pair = graphs["scaled_pair"]
        names = ("scaled_terminal_shared","scaled_terminal_private","scaled_pair")
        root = air.OUT
    else:
        src = s17 if suite=="v017" else s18
        _,pts,bank,lookup,_,valid = src.m.data(task)
        names = (("raw_shared","raw_private","raw_pair","raw_fixed") if src is s17 else
                 ("shared","private","tau1","tau0"))
        pair = src.m.graphs()[names[2]]
        root = src.OUT
    methods = {"residual":terminal_variant(pair)}
    if suite=="air":
        methods["fixed"] = terminal_variant(pair,True)
    return pts,bank,lookup,valid,root,names,methods,pair


def block(job):
    suite, task, seed = job
    pts,bank,lookup,valid,root,names,methods,pair = setup(suite,task)
    cfg = (Config(seed=seed,initial=4,budget=12,draws=128,refine=0,strata_limit=84)
           if suite=="air" else (s17 if suite=="v017" else s18).config(seed))
    source = read(root/str(task)/f"{seed}.json")
    best = min(valid.values())
    if source["seed"]!=seed or source["optimum"]!=best or source.get("route",source.get("task"))!=task:
        raise ValueError(job)
    paths = {k:source["runs"][n]["ids"] for k,n in zip(("shared","private","pair","fixed"),names)}
    def run(graph):
        opt = Optimizer(graph,cfg,revision="residual-only")
        ids = []
        for step in range(cfg.budget):
            q = opt.ask()
            i = lookup[graph.space.key(q["design"])]
            if q["detail"]["candidates"]!=len(pts)-step or i in ids:
                raise ValueError("Enumeration or duplicate")
            opt.tell(q["id"],**bank[i])
            ids.append(i)
            if opt.history[-1]["feasible"]!=(i in valid):
                raise ValueError("Feasibility mismatch")
            # Exact optimum is absorbing for all endpoints. Do not use it for selection.
            if len(ids)>=4 and min((valid.get(j,float("inf")) for j in ids))<=best+1e-9:
                break
        return ids
    if seed==SUITES[suite][1][0]:
        copy = run(pair)
        if copy!=paths["pair"][:len(copy)]:
            raise ValueError(("Baseline mismatch",job))
    paths.update({k:run(g) for k,g in methods.items()})
    scores = {}
    for mode,ids in paths.items():
        if (ids[:4]!=paths["pair"][:4] or len(set(ids))!=len(ids) or
                not all(0<=i<len(pts) for i in ids)):
            raise ValueError(job)
        score = _score(ids,valid,best,cfg.budget)
        if len(ids)!=cfg.budget and score["exact"]>len(ids):
            raise ValueError("Invalid truncation")
        scores[mode] = dict(ids=ids,**score)
    return dict(suite=suite,task=task,seed=seed,budget=cfg.budget,optimum=best,runs=scores)


if __name__=="__main__":
    with ProcessPoolExecutor(2,initializer=_worker_init) as pool:
        for suite,(tasks,seeds) in SUITES.items():
            rows = list(pool.map(block,product([suite],tasks,seeds)))
            write(OUT/f"{suite}.json",rows)
            print(suite,len(rows),flush=True)
