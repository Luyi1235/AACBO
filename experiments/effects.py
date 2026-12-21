"""Equal-information prediction and optimization, with paired seed blocks."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
import sys

import numpy as np

from aacbo import Config, Optimizer
from examples.effects_otter import effects_graph
from examples.grid_v06 import GRID, MISSIONS, OUT, PACKS, SPEED, CLIMB, response
from examples.layer2 import key
from examples.otter import problem
from examples.pilot import case, init

DEV = (95,102,105,108)
BASE = ("private","pooled","fixed","prior_only","reserve")
MODES = BASE+("within","all","grouped","no_shape","only_offset","only_loss","terms")


@lru_cache(None)
def archive(km):
    if km in MISSIONS:
        return {key(x):response(km,i) for i,x in enumerate(GRID)}
    return case(str(km),"private")[1]


@lru_cache(None)
def graph(km,mode):
    if mode.startswith("initial_"):
        return effects_graph(graph(km,"private"),km,mode.removeprefix("initial_"),stress=False)
    policy = mode if mode in BASE else "private"
    if km in MISSIONS:
        base = problem({"fixed":0.,"pooled":1.}.get(policy,policy),grid=True,
                       domain=(PACKS.items(),SPEED,CLIMB))
    else:
        base = case(str(km),policy)[0]
    return base if mode in BASE else effects_graph(base,km,mode)


def design(k):
    return dict(zip(("branch","parallel","speed","climb"),k))


def truth(km):
    base = graph(km,"private")
    good = {}
    for k,r in archive(km).items():
        if "values" in r:
            o = base.observed(design(k),r["values"])
            if all(o[n]<=0 for n in base.constraints):
                good[k] = o["energy"]
    return good


def bo(km,seed,modes):
    cfg = Config(seed=seed,initial=4,budget=12,refine=0,draws=128)
    data = archive(km)
    runs = {}
    start = None
    for m in modes:
        opt = Optimizer(graph(km,m),cfg,revision=f"v06-{km}")
        opt.run(lambda x,i:data[key(x)])
        keys = [key(r["design"]) for r in opt.history]
        if start is None:
            start = keys[:cfg.initial]
        assert start == keys[:cfg.initial] and len(set(keys))==cfg.budget
        assert all(r["detail"]["candidates"]==len(data)-i for i,r in enumerate(opt.history))
        runs[m] = dict(keys=keys,values=[r["objective"] if r["feasible"] else None for r in opt.history])
    good = truth(km)
    best = min(good.values())
    for r in runs.values():
        assert r["values"] == [good.get(k) for k in r["keys"]]
        values = r["values"]
        r["hit"] = next((i for i,v in enumerate(values,1) if v is not None and v<=best+1e-9),None)
        r["capped"] = r["hit"] or cfg.budget+1
        for n in (6,8,12):
            r[f"gap{n}"] = min((v-best for v in values[:n] if v is not None),default=None)
    return dict(km=km,seed=seed,runs=runs,optimum=best,feasible=len(good))


def metrics(km,m,seed,train,test):
    g = graph(km,m)
    data = archive(km)
    rows = [dict(design=design(k),status="complete",values=data[k]["values"]) for k in train]
    post = g.fit(rows,256,seed)
    errors = []
    for b in g.paths:
        keys = [k for k in test if k[0]==b]
        inputs = [design(k) for k in keys]
        observed = [g.observed(x,data[key(x)]["values"]) for x in inputs]
        draws = post.sample(inputs)
        mu = draws["energy"].mean(axis=1)
        y = np.array([o["energy"] for o in observed])
        lo,hi = np.quantile(draws["energy"],[.05,.95],axis=1)
        p = np.logical_and.reduce([draws[k]<=0 for k in g.constraints]).mean(axis=1)
        ok = [all(o[k]<=0 for k in g.constraints) for o in observed]
        err = [abs(y-mu),(y>=lo)&(y<=hi),hi-lo,(p-ok)**2]
        for name in ("terminal","gap","soc_delta"):
            x = np.array([[o[k] for k in g.specs[name].parents] for o in observed])
            pred = post.models[name].predict(x,b)[0]
            err.append(abs(pred-[o[name] for o in observed]))
        errors.append(np.column_stack(err))
    return dict(zip(("mae","coverage","width","brier","terminal","gap","soc"),
                    np.vstack(errors).mean(axis=0).tolist()))


def paired(args):
    km,seed,modes,pack = args
    valid = [k for k,r in archive(km).items() if "values" in r]
    rng = np.random.default_rng(seed)
    paths = [[k for k in valid if k[0]==b] for b in ("nmc","lfp")]
    for a in paths:
        rng.shuffle(a)
    result = dict(km=km,seed=seed) if pack else bo(km,seed,modes)
    result["pred"] = {}
    for n in (("pack",) if pack else (2,4,6)):
        if pack:
            train = [k for a in paths for k in a if k[1]!=sorted({q[1] for q in a})[seed]]
        else:
            train = [k for a in paths for k in a[:n]]
        test = [k for k in valid if k not in train]
        assert not set(train)&set(test) and len(train)+len(test)==len(valid)
        scores = {m:metrics(km,m,seed,train,test) for m in modes}
        result["pred"][str(n)] = dict(train=train,scores=scores)
    return result


def run(name):
    kms,seeds,modes = {"dev":(DEV,range(510,518),("private","fixed","within","grouped","terms")),
                       "stress":(DEV,range(510,518),("within","grouped","terms")),
                       "check":(MISSIONS,range(800,832),MODES)}[name]
    if name=="dev":
        modes = tuple(m if m in BASE else "initial_"+m for m in modes)
    jobs = [(km,s,modes,False) for km,s in product(kms,seeds)]
    jobs.extend((km,j,modes,True) for km,j in product(kms,range(4)))
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4,initializer=init) as pool:
        rows = list(pool.map(paired,jobs))
    for m in modes:
        regular = [r for r in rows if "runs" in r]
        print(m, "calls, MAE, pack MAE", np.round([np.mean([r["runs"][m]["capped"] for r in regular]),
              np.mean([v["scores"][m]["mae"] for r in regular for v in r["pred"].values()]),
              np.mean([r["pred"]["pack"]["scores"][m]["mae"] for r in rows if "runs" not in r])],4))
    if name=="dev":
        for r in rows:
            sections = [p["scores"] for p in r["pred"].values()]+[r.get("runs",{})]
            for section in sections:
                for m in list(section):
                    if m.startswith("initial_"):
                        section[m.removeprefix("initial_")] = section.pop(m)
    (OUT/f"{name}.json").write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    run(sys.argv[1])
