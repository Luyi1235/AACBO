"""Software control: vary only the validity of the assumed common response."""
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

from aacbo import Config, Graph, Known, Learned, Link, Local, Optimizer, Space
from examples.layer2 import OUT, save


def task(mode):
    levels = tuple(np.linspace(0., 1., 25).tolist())
    space = Space({b: dict(x=levels) for b in "abc"})
    links = tuple(Link(a, b, .95, "Assume same load response", mode != "private")
                  for a,b in ("ab", "ac", "bc"))
    local = Local((("x", "1"),), "1", links, adaptive=mode in ("physical", "unprotected", "reserve", "evidence"),
                  protect=mode != "unprotected",
                  reserve="evidence" if mode == "evidence" else mode in ("reserve", "reserve_fixed"))
    y = Learned("y", ("x",), (.22,), 0., 1., "local", local=local)
    paths = {b: [y, Known("limit", ("x",), lambda x: x-.95)] for b in space.branches}
    return Graph(space, paths, "y", {"limit": .1}), levels


def run(shift, seeds):
    def value(b, x):
        common = .8*np.cos(2*np.pi*x)+.25*np.sin(4*np.pi*x)
        return float(common-shift*(b == "b")*2*np.exp(-.5*((x-.8)/.1)**2))

    results = {}
    for name in ("private", "prior_only", "unprotected", "physical"):
        g, levels = task(name)
        rows = []
        for seed in seeds:
            cfg = Config(initial=6, budget=15, draws=64, seed=seed, refine=0)
            opt = Optimizer(g, cfg, revision="shift")
            opt.run(lambda x, i: dict(values=dict(y=value(x["branch"],x["x"]))))
            rows.append([(r["design"],r["objective"],r["feasible"]) for r in opt.history])
            if name != "private":
                reference = results["private"][len(rows)-1]
                assert [r[0] for r in rows[-1][:6]] == [r[0] for r in reference[:6]]
        results[name] = rows
    optimum = min(value(b,x) for b in "abc" for x in levels if x <= .95)
    summary = {}
    for name, rows in results.items():
        hits = [next((i for i,(_,v,ok) in enumerate(run,1) if ok and v <= optimum+1e-9),16) for run in rows]
        gaps = [min(v for _,v,ok in run if ok)-optimum for run in rows]
        summary[name] = dict(hits=sum(h<16 for h in hits), capped=mean(hits), gap=mean(gaps),
                             calls=hits, final_gaps=gaps)
    print(shift, {k: (v["hits"], v["capped"], v["gap"]) for k,v in summary.items()}, flush=True)
    return dict(seeds=list(seeds), optimum=optimum, summary=summary, histories=results)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        for name, seeds in [("shift",range(60,76)), ("shift_new",range(100,116))]:
            save(name+".json", {s: run(s, seeds) for s in (0., .5, 1.)})
