"""Seed-paired comparison with fixed mixture; raw counts, not pooled tasks."""
if __name__=="__main__":
    from experiments.launch_v010 import bind
    bind("layer2-summary")

import numpy as np
from experiments.layer2_selection import SUITES, OUT, read, write


def summarize(rows,draws):
    def values(m,k):
        return np.array([r["runs"][m][k] for r in rows],float)
    result = {}
    for name in ("fixed","shared","private","residual","half","pair"):
        t = values(name,"within005")
        d = t-values("fixed","within005")
        boot = d.reshape(-1,24).mean(axis=0)[draws].mean(axis=1)
        ci = np.percentile(boot,[2.5,97.5])
        n = len(t)
        hits = int(sum(t<=rows[0]["budget"]))
        result[name] = dict(mean=float(t.mean()),delta=float(d.mean()),ci=ci.tolist(),
                            n=n,hits=hits,exact=int(sum(values(name,"exact")<=rows[0]["budget"])),
                            regret=float(values(name,"final_regret").mean()),
                            passes=bool(hits==n and ci[1]<=.25))
    return result


if __name__=="__main__":
    result = {}
    for suite,(tasks,seeds) in SUITES.items():
        rows = read(OUT/f"{suite}.json")
        assert [(r["task"],r["seed"]) for r in rows]==[(k,s) for k in tasks for s in seeds]
        draws = np.random.default_rng(20261214).integers(24,size=(10000,24))
        groups = {"all":rows}
        if suite!="air":
            groups["heterogeneous"]=[r for r in rows if not r["task"].startswith("shared_")]
        groups.update({str(t):[r for r in rows if r["task"]==t] for t in tasks})
        result[suite] = {k:summarize(v,draws) for k,v in groups.items()}
        for k,group in result[suite].items():
            if k in ("all","heterogeneous","mixed_constraints","climb_efficiency"):
                print(suite,k,group["half"])
                print([(m,round(s["mean"],3),s["hits"],s["passes"]) for m,s in group.items()])
    write(OUT/"summary.json",result)
