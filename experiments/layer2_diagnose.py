"""Replay first differing decisions, including reverse examples, at common histories."""
if __name__=="__main__":
    from experiments.launch_v010 import bind
    bind("layer2-diagnostics")

from unittest.mock import patch
import numpy as np
from aacbo import search
from experiments.layer2_selection import OUT, read, write, models, setup, config


def trace(row):
    suite,task,seed = row["suite"],row["task"],row["seed"]
    a,b = (row["runs"][k] for k in ("residual","fixed"))
    j = next((i for i,(x,y) in enumerate(zip(a["ids"],b["ids"])) if x!=y),None)
    if j is None or j>=min(a["within005"],b["within005"]):
        return None
    pts,bank,lookup,valid,*_ = setup(suite,task)
    ids = a["ids"][:j]
    hist = [dict(design=pts[i],status="complete",values=bank[i]["values"],
                 objective=valid.get(i),feasible=i in valid) for i in ids]
    incumbent = min((valid[i] for i in ids if i in valid),default=None)
    pair = [a["ids"][j],b["ids"][j]]
    info = dict(task=task,seed=seed,step=j+1,incumbent=incumbent,
                miss=a["within005"]>row["budget"],delta=a["within005"]-b["within005"],
                points=[pts[i] for i in pair],truth=[valid.get(i) for i in pair])
    for name,g in models(suite,task).items():
        with patch.object(search,"acquisition",wraps=search.acquisition) as call:
            p,detail = search.select(g,hist,incumbent,config(suite,seed))
            post = call.call_args_list[0].args[1]
        if name in ("residual","fixed"):
            assert lookup[g.space.key(p)]==row["runs"][name]["ids"][j]
        d = info[name] = dict(selected=lookup[g.space.key(p)],candidates=[])
        for i in pair:
            v = post.sample([pts[i]])
            ok = np.logical_and.reduce([v[k]<=0 for k in g.constraints])
            y = v["energy"]
            imp = np.maximum(incumbent-y,0) if incumbent is not None else np.ones_like(y)
            prob = search.usability(g.space,[pts[i]],hist)[0][0]
            score = float(prob*(imp*ok).mean())
            if i==d["selected"]:
                assert np.isclose(score,detail["score"],atol=1.e-9)
            d["candidates"].append(dict(mean=float(y.mean()),sd=float(y.std()),
                feasibility=float(ok.mean()),score=score,unconstrained=float(prob*imp.mean())))
    return info


if __name__=="__main__":
    data = [v for r in read(OUT/"v017.json") if (v:=trace(r)) is not None]
    write(OUT/"divergence.json",data)
    for group in ([v for v in data if v["miss"]],[v for v in data if v["delta"]<0]):
        print(len(group),"first decisions")
        for mode in ("residual","fixed","half"):
            q = [v[mode]["candidates"] for v in group]
            print(mode, "both certainly feasible",sum(min(c["feasibility"] for c in x)==1 for x in q),
                  "reversals removing constraints",sum(
                      (p["score"]-s["score"])*(p["unconstrained"]-s["unconstrained"])<0 for p,s in q))
        print("truth fixed better",sum((v["truth"][1] or np.inf)<(v["truth"][0] or np.inf) for v in group))
