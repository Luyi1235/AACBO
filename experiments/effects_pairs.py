"""Blind, equal-mass check. Additional rows are never used for training."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from aacbo import Graph, Space
from examples.grid_v06 import MISSIONS, SPEED, CLIMB, OUT
from examples.otter import parameters, adapt, ROOT
from experiments.effects import archive, design, graph, MODES


def inputs(v,h):
    return [dict(branch=b,parallel=p,speed=v,climb=h) for b,p in (("nmc",150),("lfp",240))]


def path(km,x):
    return OUT/"equal_mass"/f"{km}_{x['branch']}_{x['speed']}_{x['climb']}.jsonl"


def generate(job):
    km,x = job
    sys.path.insert(0,str(ROOT/"experiments"))
    from electric import record
    file = path(km,x)
    args = parameters(x,km)
    row = json.loads(file.read_text()) if file.exists() else record(file,**args)
    if row["design"] != args or "values" not in adapt(row,km):
        raise ValueError(file)
    return file.name


def check():
    rows = []
    for km in MISSIONS:
        train = [dict(design=design(k),status="complete",values=r["values"])
                 for k,r in archive(km).items() if "values" in r]
        for m in MODES:
            base = graph(km,m)
            extra = {"nmc":150,"lfp":240}
            space = Space({b:dict(d,parallel=tuple(sorted((*d["parallel"],extra[b]))))
                           for b,d in base.space.branches.items()})
            g = Graph(space,base.paths,base.objective,base.constraints)
            post = g.fit(train,1024,117)
            for v,h in product(SPEED,CLIMB):
                a,b = inputs(v,h)
                delta = post.contrast(a,b)["energy"]
                raw = [json.loads(path(km,x).read_text()) for x in (a,b)]
                assert all(r["design"]==parameters(x,km) and abs(r["battery_kg"]-1226.88)<1e-6
                           for r,x in zip(raw,(a,b)))
                obs = [g.observed(x,adapt(r,km)["values"]) for x,r in zip((a,b),raw)]
                actual = obs[1]["energy"]-obs[0]["energy"]
                node = post.models["terminal"].components[0]
                u = np.array([[o[k] for k in g.specs["terminal"].parents] for o in obs])
                pred = [post.models["terminal"].predict(q[None,:],x["branch"])[0][0]
                        for x,q in zip((a,b),u)]
                contributions = {}
                if m == "terms":
                    for x,q in zip((a,b),u):
                        c = node.explain(q[None,:],x["branch"])
                        contributions[x["branch"]] = {key:w[0].tolist() for key,w in c.items()}
                rows.append(dict(km=km,mode=m,speed=v,climb=h,truth=actual,mean=float(delta.mean()),
                                 interval=np.quantile(delta,[.05,.95]).tolist(),
                                 true_terminal=obs[1]["terminal"]-obs[0]["terminal"],
                                 predicted_terminal=float(pred[1]-pred[0]),contributions=contributions))
    (OUT/"switch.json").write_text(json.dumps(rows,indent=1,allow_nan=False),encoding="utf-8")
    for m in MODES:
        group = [r for r in rows if r["mode"]==m]
        print(m, np.mean([abs(r["mean"]-r["truth"]) for r in group]),
              np.mean([r["predicted_terminal"] for r in group]),np.mean([r["true_terminal"] for r in group]))


if __name__=="__main__":
    if "generate" in sys.argv:
        (OUT/"equal_mass").mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(generate,[(km,x) for km,v,h in product(MISSIONS,SPEED,CLIMB) for x in inputs(v,h)]))
    with threadpool_limits(1):
        check()
