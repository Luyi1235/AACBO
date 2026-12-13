"""Report both positive and negative paired differences and held-out contrasts."""
from itertools import product
import json

import numpy as np

from experiments.adaptive import (OUT, MISSIONS, SEEDS, MODES, SPEED, CLIMB,
                                  graph, data, history, design, init)


def contrasts(scale):
    rows = []
    for km, (a,b) in product(MISSIONS, ((125,200),(150,240))):
        bank = data(km)[1]
        train = [k for k,r in bank.items() if k[1] not in (a,b) and "values" in r]
        for mode in MODES:
            g = graph(km,mode,scale)
            post = g.fit(history(km,train),1024,317)
            for v,h in product(SPEED,CLIMB):
                keys = [("nmc",a,v,h),("lfp",b,v,h)]
                obs = [g.observed(design(k),bank[k]["values"]) for k in keys]
                assert abs(obs[1]["mass"]-obs[0]["mass"]) < 1e-8
                y = obs[1]["energy"]-obs[0]["energy"]
                d = post.contrast(*map(design, keys))["energy"]
                lo,hi = np.quantile(d,[.05,.95])
                rows.append(dict(km=km,mode=mode,keys=keys,actual=y,mean=float(d.mean()),
                                 interval=[lo,hi],covered=bool(lo<=y<=hi),
                                 terminal=post.models["terminal"].structure))
    return rows


def report(rows, pairs):
    assert [(r["km"],r["seed"]) for r in rows] == list(product(MISSIONS, SEEDS))
    draws = np.random.default_rng(783).integers(len(SEEDS),size=(10000,len(SEEDS)))
    scores = {}
    for mode in MODES:
        runs = [r["runs"][mode] for r in rows]
        measures = {k:[np.mean([f[k] for f in r["pred"]]) for r in runs]
                    for k in runs[0]["pred"][0]}
        measures["calls"] = [r["hit"] for r in runs]
        scores[mode] = {k:np.array(v).reshape(len(MISSIONS),-1) for k,v in measures.items()}
    results = {}
    for mode in MODES:
        runs = [r["runs"][mode] for r in rows]
        out = results[mode] = {}
        for k,x in scores[mode].items():
            info = out[k] = dict(mean=float(x.mean()), by_km=x.mean(axis=1).tolist())
            for cand in ("adaptive","calibrated"):
                d = scores[cand][k]-x
                boot = d.mean(axis=0)[draws].mean(axis=1)
                info[cand+"_minus_control"] = dict(delta=float(d.mean()),
                    ci=np.quantile(boot,[.025,.975]).tolist(),
                    lower_equal_higher=[int((np.sign(d)==i).sum()) for i in (-1,0,1)])
        for n in (6,8,12):
            gaps = [min(v for v in r["values"][:n] if v is not None)-row["optimum"]
                    for r,row in zip(runs,rows) if any(v is not None for v in r["values"][:n])]
            out[str(n)] = dict(hits=sum(r["hit"]<=n for r in runs),
                               no_feasible=len(runs)-len(gaps), gap=float(np.mean(gaps)) if gaps else None)
        keep = [p for p in pairs if p["mode"]==mode]
        out["switch"] = dict(mae=float(np.mean([abs(p["mean"]-p["actual"]) for p in keep])),
                             covered=sum(p["covered"] for p in keep), count=len(keep))
        if "structures" in runs[0]:
            out["weights"] = {node:{name:np.mean([[s[node][name]["weight"] for s in r["structures"]]
                            for r in runs], axis=0).tolist() for name in opts}
                            for node,opts in runs[0]["structures"][0].items()}
            out["evidence_10"] = {}
            for node,a,b in (("terminal","offset","shared"),("terminal","offset","private"),
                             ("gap","private","shared"),("gap","private","partial")):
                d = np.array([[s[node][a]["log_evidence"]-s[node][b]["log_evidence"]
                               for s in r["structures"]] for r in runs])
                out["evidence_10"][f"{node}:{a}/{b}"] = {
                    a:(d>=np.log(10)).sum(axis=0).tolist(), b:(d<=-np.log(10)).sum(axis=0).tolist(),
                    "undecided":(abs(d)<np.log(10)).sum(axis=0).tolist()}
        print(mode, np.round([out[k]["mean"] for k in scores[mode]],5),out["6"],out["switch"])
    return results


if __name__ == "__main__":
    init()
    pairs = contrasts(json.loads((OUT/"calibration.json").read_text())["scale"])
    rows = json.loads((OUT/"check.json").read_text())
    for name, content in (("switch",pairs),("summary",report(rows,pairs))):
        (OUT/f"{name}.json").write_text(json.dumps(content, indent=2, allow_nan=False))
