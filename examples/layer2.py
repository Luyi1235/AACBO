"""Paired screening, with no archived objective used for selection or stopping."""
import json
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

from aacbo import Config, Optimizer
from examples.check_contrast import check
from examples.otter import ROOT, adapt, problem
from experiments.campaign import designs, params


OUT = ROOT/"results/framework_v04"
POLICIES = {"private": "private", "fixed": 0., "pooled": 1., "average": "average",
            "guarded": "guarded", "local_tail": "local_tail", "local": "local", "physical": "physical",
            "prior_only": "prior_only", "unprotected": "unprotected"}
SEEDS = range(40, 52)
BUDGET = 12


def archive(km):
    records = {}
    for i, (b, p, v, h) in enumerate(designs(km, True)):
        if v > 70:
            continue
        file = ROOT/f"results/native{km}/{i:03}.jsonl"
        row = json.loads(file.read_text(encoding="utf-8"))
        if row["design"] != params(i, km, True):
            raise ValueError(file)
        records[b, p, v, h] = adapt(row, km)
    if len(records) != 48:
        raise ValueError("Unexpected grid size")
    return records


def key(x):
    return x["branch"], x["parallel"], x["speed"], x["climb"]


def replay(km):
    data = archive(km)
    runs = {name: [] for name in POLICIES}
    for seed in SEEDS:
        start = None
        cfg = Config(initial=4, budget=BUDGET, draws=64, seed=seed, refine=0)
        for name, policy in POLICIES.items():
            graph = problem(policy, grid=True, mission=km)
            opt = Optimizer(graph, cfg, revision=f"layer2-{km}")
            opt.run(lambda x, i: data[key(x)])
            keys = [key(r["design"]) for r in opt.history]
            if start is None:
                start = keys[:cfg.initial]
            assert keys[:cfg.initial] == start and len(set(keys)) == BUDGET
            assert all(r["detail"]["candidates"] == len(data)-i for i, r in enumerate(opt.history))
            runs[name].append(dict(seed=seed, history=opt.history))
    # Only after all searches, compute a reference from this finite grid.
    feasible = []
    for (b, p, v, h), result in data.items():
        if "values" not in result:
            continue
        obs = graph.observed(dict(branch=b, parallel=p, speed=v, climb=h), result["values"])
        if all(obs[k] <= 0 for k in graph.constraints):
            feasible.append(obs[graph.objective])
    optimum = min(feasible)
    summary = {}
    for name, batch in runs.items():
        for run in batch:
            valid = [(i, r["objective"]) for i, r in enumerate(run["history"], 1) if r["feasible"]]
            run["first"] = min((i for i, _ in valid), default=None)
            run["hit"] = min((i for i, v in valid if v <= optimum+1e-9), default=None)
            run["capped"] = run["hit"] or BUDGET+1
            run["best"] = min((v for _, v in valid), default=None)
        best = [r["best"] for r in batch if r["best"] is not None]
        summary[name] = dict(feasible_runs=len(best), hits=sum(r["hit"] is not None for r in batch),
                             capped=mean(r["capped"] for r in batch),
                             first=mean(r["first"] or BUDGET+1 for r in batch),
                             gap=mean(best)-optimum if best else None)
    for name, batch in runs.items():
        for ref in ("local", "physical"):
            diff = np.array([a["capped"]-b["capped"] for a,b in zip(runs[ref], batch)])
            summary[name][ref+"_win_tie_loss"] = [int((np.sign(diff) == s).sum()) for s in (-1,0,1)]
    print(km, optimum, {n: (v["hits"], v["capped"]) for n, v in summary.items()}, flush=True)
    save(f"replay{km}.json", runs)
    return dict(optimum=optimum, feasible_designs=len(feasible), summary=summary)


def save(name, data):
    (OUT/name).write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        check(tuple(POLICIES.values()), "framework_v04/contrast.json")
        save("summary.json", {km: replay(km) for km in (95, 102, 105)})
