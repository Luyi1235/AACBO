"""Paired, finite-domain v0.5 development and confirmation runs."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import sys
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

from aacbo import Config, Optimizer
from examples.layer2 import archive, key
from examples.otter import problem
from examples.pilot_grid import GRID, OUT, PACKS, SPEED, CLIMB, raw
from examples.shift_layer2 import task


MODES = ("private", "prior_only", "physical", "reserve_fixed", "reserve", "evidence")
SHIFTS = {"common": ("b", .8, .1, 0.), "strong": ("b", .8, .1, 2.),
          "left": ("c", .18, .1, 2.), "narrow": ("a", .76, .07, 2.),
          "wide": ("c", .29, .14, 1.5), "adverse": ("a", .44, .11, -1.5)}


@lru_cache(None)
def case(label, mode):
    if label in SHIFTS:
        b, center, width, depth = SHIFTS[label]
        g, levels = task(mode)
        data = {(k,x): dict(values=dict(y=float(.8*np.cos(2*np.pi*x)+.25*np.sin(4*np.pi*x)
                - depth*(k == b)*np.exp(-.5*((x-center)/width)**2))))
                for k,x in product("abc", levels)}
        return g, data, 6, 15
    km = int(label)
    policy = {"fixed": 0., "pooled": 1.}.get(mode, mode)
    if km == 108:
        g = problem(policy, grid=True, domain=(PACKS.items(), SPEED, CLIMB))
        data = {key(x): raw(i) for i,x in enumerate(GRID)}
    else:
        g = problem(policy, grid=True, mission=km)
        data = archive(km)
    return g, data, 4, 12


def paired(job):
    label, seed, modes = job
    synthetic = label in SHIFTS
    def identify(x):
        return (x["branch"], x["x"]) if synthetic else key(x)
    runs = {}
    start = None
    for mode in modes:
        graph, data, initial, budget = case(label, mode)
        cfg = Config(seed=seed, initial=initial, budget=budget, draws=64, refine=0)
        opt = Optimizer(graph, cfg, revision="pilot-"+label)
        opt.run(lambda x, i: data[identify(x)])
        keys = [identify(r["design"]) for r in opt.history]
        if start is None:
            start = keys[:initial]
        assert start == keys[:initial] and len(set(keys)) == budget
        assert all(r["detail"]["candidates"] == len(data)-i for i,r in enumerate(opt.history))
        runs[mode] = dict(keys=keys, values=[r["objective"] if r["feasible"] else None for r in opt.history],
                          failures=sum(r["status"] != "complete" for r in opt.history))
    feasible = []
    for k,result in data.items():
        if "values" not in result:
            continue
        design = dict(zip(("branch","x") if synthetic else ("branch","parallel","speed","climb"),k))
        obs = graph.observed(design,result["values"])
        if all(obs[n] <= 0 for n in graph.constraints):
            feasible.append(obs[graph.objective])
    optimum = min(feasible)
    for r in runs.values():
        valid = [(i,v) for i,v in enumerate(r["values"],1) if v is not None]
        r["gap"] = min(v for i,v in valid)-optimum if valid else None
        r["hit"] = next((i for i,v in valid if v<=optimum+1e-9),None)
        r["capped"] = r["hit"] or budget+1
        if synthetic:
            b, center, width, _ = SHIFTS[label]
            r["visit"] = next((i for i,(k,x) in enumerate(r["keys"],1)
                               if k == b and abs(x-center)<=width+1e-12),None)
    return dict(label=label, seed=seed, optimum=optimum, feasible=len(feasible), runs=runs)


def init():
    threadpool_limits(1)


def suite(name):
    if name in ("dev", "release"):
        labels, seeds = ("strong","common","102"), [*range(60,76),*range(100,116)]
    elif name == "check":
        labels, seeds = (*SHIFTS, "95","102","105","108"), range(200,224)
    else:
        raise ValueError(name)
    jobs = [(label,seed,("evidence",) if name == "release" else
             MODES if label in SHIFTS else MODES+("fixed","pooled","guarded","average"))
            for label,seed in product(labels,seeds)]
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4, initializer=init) as pool:
        rows = []
        for row in pool.map(paired,jobs):
            rows.append(row)
            if len(rows) == len(seeds):
                label = row["label"]
                (OUT/f"{name}_{label}.json").write_text(json.dumps(rows,allow_nan=False), encoding="utf-8")
                print(label, {m:(sum(r["runs"][m]["hit"] is not None for r in rows),
                                  round(float(np.mean([r["runs"][m]["capped"] for r in rows])),2))
                              for m in row["runs"]}, flush=True)
                rows = []


if __name__ == "__main__":
    suite(sys.argv[1])
