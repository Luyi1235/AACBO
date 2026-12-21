"""Conditional terminal-hypothesis diagnostics on fixed archived BO histories."""
from unittest.mock import patch
import csv

from experiments.launch_v010 import bind

if __name__=="__main__":
    bind()

import numpy as np

from aacbo import Config, search
from experiments.analyze_v010 import audited, DEST
from experiments.pilot_v010 import KM, SEEDS, case_data, read, write

OUT = DEST/"mechanism"
NAMES = ("shared","offset","private")


def trace(label,seed,run,t):
    gs,pts,bank,lookup,obs,valid = case_data(label)
    g = gs["adaptive"]
    history = [dict(design=pts[i],status="complete",values=bank[i]["values"],
                    objective=obs[i]["energy"],feasible=i in valid) for i in run["ids"][:t]]
    incumbent = min((r["objective"] for r in history if r["feasible"]),default=None)
    original = search.acquisition
    captured = {}
    def capture(graph,post,points,h,best):
        scores = original(graph,post,points,h,best)
        captured.update(post=post,points=points,scores=scores)
        return scores
    with patch.object(search,"acquisition",capture):
        chosen,_ = search.select(g,history,incumbent,Config(seed=seed,initial=4,budget=12,draws=128,refine=0))
    assert lookup[g.space.key(chosen)]==run["ids"][t]
    post = captured["post"]
    weights = post.models["terminal"].weights
    np.testing.assert_allclose(weights,[run["structures"][t-4]["terminal"][k]["weight"] for k in NAMES])
    return g,history,incumbent,captured


def moments(post,points,incumbent,deep):
    """Use the same normal draws and downstream structure choices for all hypotheses."""
    g = post.graph
    model = post.models["terminal"]
    assert model.spec.effects.names==NAMES
    n = post.draws
    choice = post.choice["terminal"]
    batch = {}
    for branch in g.paths:
        idx = [j for j,p in enumerate(points) if p["branch"]==branch]
        if not idx:
            continue
        pts = [points[j] for j in idx]
        values = post.sample(pts)
        inputs = np.column_stack([values[k][:,0] for k in model.spec.parents])
        params = [c.project(inputs,branch)[:2] for c in model.components]
        def propagate(mu,sd):
            terminal = mu[:,None]+sd[:,None]*post.z["terminal"]
            sample = post._sample_node
            def force(name,x,b):
                return terminal if name=="terminal" else sample(name,x,b)
            with patch.object(post,"_sample_node",force):
                draws = post.sample(pts)
            y = draws["energy"]
            f = np.logical_and.reduce([draws[k]<=0 for k in g.constraints])
            gain = np.ones_like(y) if incumbent is None else np.maximum(incumbent-y,0.)
            return y,f,gain
        ref = None
        for i,(mu,sd) in enumerate(params):
            y,f,gain = propagate(mu,sd)
            if i==0:
                ref = f,gain
            score = f*gain
            metrics = dict(mu=mu,var=sd**2,energy_mu=y.mean(1),energy_var=y.var(1),
                           feasible=f.mean(1),unconstrained=gain.mean(1),conditional=score.mean(1),
                           raw=(score*(choice==i)).mean(1))
            if deep and i==2:
                for key,pair in (("mean_reset",(params[0][0],sd)),("sd_reset",(mu,params[0][1]))):
                    _,mask,imp = propagate(*pair)
                    metrics[key] = (mask*imp).mean(1)
                metrics["feas_reset"] = (ref[0]*gain).mean(1)
                metrics["gain_reset"] = (f*ref[1]).mean(1)
            for key,x in metrics.items():
                batch.setdefault((i,key),np.empty(len(points)))[idx] = x
    return batch


def evaluate(label,seed,run,t,draws,writer):
    g,h,best,cap = trace(label,seed,run,t)
    points = cap["points"]
    post = cap["post"] if draws==128 else g.fit(h,draws,cap["post"].seed)
    w = post.models["terminal"].weights
    deep = label in KM and t==5 and run["within005"]>t
    _,_,_,lookup,obs,valid = case_data(label)
    ids = [lookup[g.space.key(x)] for x in points]
    usable,_ = search.usability(g.space,points,h)
    vals = moments(post,points,best,deep)
    raw = np.array([usable*vals[i,"raw"] for i in range(3)])
    if draws==128:
        np.testing.assert_allclose(raw.sum(0),cap["scores"][:,0],atol=1e-11)
    terms = np.array([usable*vals[i,"conditional"] for i in range(3)])
    weighted = terms*w[:,None]
    mass = w[:2].sum()
    if mass==0:
        from scipy.special import softmax
        prob = softmax([c.log_evidence for c in post.models["terminal"].components[:2]])
    else:
        prob = w[:2]/mass
    scores = dict(full=weighted.sum(0),no_private=prob@terms[:2],private=terms[2])
    if deep:
        for name in ("mean_reset","sd_reset","feas_reset","gain_reset"):
            scores[name] = weighted[:2].sum(0)+usable*w[2]*vals[2,name]
    picked = {k:int(np.argmax(s)) for k,s in scores.items()}
    picked["original"] = ids.index(run["ids"][t])
    limit = min(valid.values())*1.005+1e-9
    def actual(j):
        y = valid.get(ids[j])
        return (float(y is not None) if best is None else
                max(0.,best-y) if y is not None else 0.)
    record = dict(label=label,seed=seed,step=t+1,draws=draws,incumbent=best,
                  pending=run["within005"]>t,weights=w.tolist(),
                  samples=np.bincount(post.choice["terminal"],minlength=3).tolist(),
                  picks={k:ids[j] for k,j in picked.items()},
                  hits={k:valid.get(ids[j],np.inf)<=limit for k,j in picked.items()},
                  realized={k:actual(j) for k,j in picked.items()})
    a,b = picked["full"],picked["no_private"]
    d0 = scores["no_private"][b]-scores["no_private"][a]
    d3 = terms[2,a]-terms[2,b]
    record["flip_threshold"] = float(d0/(d0+d3)) if a!=b and d0+d3>0 else None
    record["margin"] = (weighted[:,a]-weighted[:,b]).tolist()
    record["raw_margin"] = (raw[:,picked["original"]]-raw[:,b]).tolist()
    record["tie"] = {k:int(np.sum(s==s.max())) for k,s in scores.items()}
    record["details"] = {}
    for j in range(len(ids)):
        metrics = []
        for i in range(3):
            row = {key:float(x[j]) for (index,key),x in vals.items() if index==i}
            row.update(weight=float(w[i]),contribution=float(weighted[i,j]),actual_score=float(raw[i,j]))
            metrics.append(row)
            if writer:
                writer.writerow([label,seed,t+1,draws,ids[j],NAMES[i],best,usable[j],obs[ids[j]]["energy"],
                                 ids[j] in valid,actual(j),*[row[k] for k in FIELDS]])
        if j in picked.values():
            record["details"][ids[j]] = dict(parts=metrics,true_y=obs[ids[j]]["energy"],
                                             feasible=ids[j] in valid,usability=float(usable[j]))
    return record


FIELDS = ("weight","mu","var","energy_mu","energy_var","feasible","unconstrained","conditional",
          "contribution","actual_score")


def main():
    data,_ = audited()
    OUT.mkdir(parents=True,exist_ok=True)
    for label in (*KM,"same","shape","local"):
        rows = []
        with (OUT/f"{label}.csv").open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case","seed","step","draws","id","hypothesis","incumbent","usability",
                             "true_energy","true_feasible","realized",*FIELDS])
            for seed,r in zip(SEEDS,data[label,"main"]):
                a = r["adaptive"]
                for t in range(4,12):
                    if label in KM or a["within005"]>t:
                        rows.append(evaluate(label,seed,a,t,128,writer))
                if label in KM and a["within005"]>5:
                    rows.append(evaluate(label,seed,a,5,1024,writer))
        write(OUT/f"{label}.json",rows)
        print(label,len(rows),flush=True)


if __name__=="__main__":
    main()
