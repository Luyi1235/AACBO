"""Paired, archive-only terminal prior study."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys
from dataclasses import replace

from experiments.launch_v010 import bind

if __name__=="__main__":
    bind()

import numpy as np
from scipy.special import ndtr,logsumexp
from aacbo import Config,Graph,Optimizer
from examples.residual_otter import residual_graph
from experiments.pilot_v010 import (OUT as PILOT,KM,CASES,SEEDS,case_data,limit,read,write,probe)
from experiments.early import cases, OUT as EARLY
from experiments.trend import MISSIONS, SEEDS as OLD

OUT = PILOT.parent/"residual_v011"
MODES = dict(scale=("original","quadratic"),residual=("residual","original"),
             combined=("residual","quadratic"),fallback=("fallback","quadratic"),
             bridge=("fallback","original"),fit=("original","fit"),
             split=("residual","fit"),guard=("fallback","fit"),
             **{m:("original","fit") for m in ("shared","grouped","private")})


@lru_cache(None)
def archive(label):
    if label in MISSIONS:
        graphs,pts,bank,lookup,obs,valid = cases(label,"free")
        g = graphs["free"]
        old = [r["runs"]["free"] for r in read(EARLY/"free"/f"{label}.json")]
    else:
        graphs,pts,bank,lookup,obs,valid = case_data(label)
        g = graphs["adaptive"]
        folder = PILOT/("stage1" if label in CASES else "stage2")/"main"/str(label)
        old = [read(folder/f"{s}.json")["runs"]["adaptive"] for s in SEEDS]
    return g,pts,bank,lookup,obs,valid,old


def calibration(g,pts,bank,ids,seed):
    # Predict the next archived observation before revealing it.
    hist,metrics = [],[]
    for i in ids:
        p,y = pts[i],bank[i]["values"]
        if len(hist)>=4:
            m = g.fit(hist,128,seed).models["terminal"]
            x = g.observed(p,y)
            q = np.array([[x[k] for k in m.spec.parents]])
            moments = [c.project(q,p["branch"]) for c in m.components]
            mu = np.array([a[0] for a,_,_ in moments])
            sd = np.sqrt([b[0]**2+m.spec.nugget*m.spec.sd**2 for _,b,_ in moments])
            z = (y["terminal"]-mu)/sd
            logpdf = -.5*z*z-np.log(sd*np.sqrt(2*np.pi))
            w = m.weights
            pit = w@ndtr(z)
            metrics.append(dict(h1_covered=bool(.05<=ndtr(z[0])<=.95),h1_sd=float(sd[0]),
                                h1_nll=float(-logpdf[0]),covered=bool(.05<=pit<=.95),
                                nll=float(-logsumexp(logpdf,b=w)),mae=abs(float(w@mu)-y["terminal"]),
                                weights=dict(zip(m.structure,w.tolist()))))
        hist.append(dict(design=p,status="complete",values=y))
    return metrics


def job(args):
    label,seed,modes = args
    g,pts,bank,lookup,obs,valid,old = archive(label)
    ref = old[(OLD if label in MISSIONS else SEEDS).index(seed)]
    result = {}
    for mode in modes:
        if mode=="v010":
            graph = g
        else:
            structure,scale = MODES[mode]
            if scale=="fit":
                scale = read(OUT/"fit.json")["fraction"]
            graph = residual_graph(g,structure=structure,scale=scale)
            if mode in ("shared","grouped","private"):
                control = case_data(label)[0][mode]
                spec = replace(graph.specs["terminal"],effects=control.specs["terminal"].effects)
                graph = Graph(control.space,{b:[spec if n.name=="terminal" else n for n in p]
                              for b,p in control.paths.items()},control.objective,control.constraints)
        cfg = Config(seed=seed,initial=4,budget=12,draws=128,refine=0)
        opt = Optimizer(graph,cfg,revision="residual")
        opt.run(lambda p,i:bank[lookup[graph.space.key(p)]])
        ids = [lookup[graph.space.key(r["design"])] for r in opt.history]
        assert ids[:4]==ref["ids"][:4] and len(set(ids))==12
        if mode=="v010":
            assert ids==ref["ids"]
        assert all(r["detail"]["candidates"]==len(pts)-j for j,r in enumerate(opt.history))
        def hit(ratio):
            return next((n for n,i in enumerate(ids,1)
                         if valid.get(i,np.inf)<=min(valid.values())*ratio+1e-9),13)
        r = result[mode] = dict(ids=ids,within=hit(1.005),exact=hit(1.),
                                 calibration=calibration(graph,pts,bank,ref["ids"],seed))
        if label in CASES:
            r["probe"] = probe(graph,pts,bank,seed)[6]
    return dict(seed=seed,label=label,runs=result)


if __name__=="__main__":
    labels = {"pilot":KM,"synthetic":CASES,"archive":MISSIONS}[sys.argv[1]]
    modes = tuple(sys.argv[2:]) or (("v010",*MODES) if sys.argv[1]=="pilot" else
                                   ("v010","fit","split","guard"))
    with ProcessPoolExecutor(2,initializer=limit) as pool:
        for label in labels:
            seeds = OLD if label in MISSIONS else SEEDS
            rows = list(pool.map(job,[(label,s,modes) for s in seeds]))
            for m in modes:
                write(OUT/m/f"{label}.json",[r["runs"][m] for r in rows])
            print(label,{m:round(np.mean([r["runs"][m]["within"] for r in rows]),3)
                         for m in modes},flush=True)
