"""Matched scores, by mission and by disjoint seed panel."""
from experiments.launch_v010 import bind
if __name__=="__main__":
    bind()
import numpy as np
from experiments.residual import OUT,KM,CASES,MISSIONS,read,write,archive,PILOT,SEEDS,MODES
from experiments.analyze_v010 import paired
from examples.residual_otter import residual_graph
from aacbo import Config,search


def sixth():
    flipped = {(r["km"],r["seed"]) for r in read(PILOT/"analysis/mechanism/summary.json")["cases"]}
    results = {}
    for mode in ("v010","fit","split","guard"):
        rows = []
        for k in KM:
            base,pts,bank,lookup,obs,valid,old = archive(k)
            g = base if mode=="v010" else residual_graph(base,structure=MODES[mode][0],
                                                         scale=read(OUT/"fit.json")["fraction"])
            for seed,r in zip(SEEDS,old):
                if r["within005"]<=5:
                    continue
                ids = r["ids"][:5]
                h = [dict(design=pts[i],values=bank[i]["values"],status="complete",
                          objective=obs[i]["energy"],feasible=i in valid) for i in ids]
                p,d = search.select(g,h,min(valid[i] for i in ids if i in valid),
                                    Config(seed=seed,budget=12,initial=4,draws=128,refine=0))
                i = lookup[g.space.key(p)]
                if mode=="v010":
                    assert i==r["ids"][5]
                rows.append(dict(km=k,seed=seed,flipped=(k,seed) in flipped,id=i,
                                 hit=valid.get(i,np.inf)<=1.005*min(valid.values())+1e-9,
                                 weights={k:v["weight"] for k,v in d["structures"]["terminal"].items()}))
        results[mode] = rows
    return results


def summary(labels,modes):
    result = {}
    data = {}
    for m in modes:
        rows = []
        for k in labels:
            part = read(OUT/m/f"{k}.json")
            _,pts,_,_,_,valid,old = archive(k)
            assert len(part)==len(old)==24
            for r,ref in zip(part,old):
                ids = r["ids"]
                assert ids[:4]==ref["ids"][:4] and len(set(ids))==len(ids)==12
                assert all(0<=i<len(pts) for i in ids)
                for metric,tol in (("within",1.005),("exact",1)):
                    assert r[metric]==next((j for j,i in enumerate(ids,1)
                        if valid.get(i,np.inf)<=min(valid.values())*tol+1e-9),13)
            rows.extend(part)
        data[m] = rows
        s = result[m] = {}
        for metric in ("within","exact"):
            x = np.array([r[metric] for r in rows])
            d = x-np.array([r[metric] for r in data["v010"]])
            s[metric] = dict(mean=float(x.mean()),by6=int(sum(x<=6)),by12=int(sum(x<=12)),**paired(d))
        for name,steps in (("all",range(8)),("fifth",[0])):
            cal = [r["calibration"][j] for r in rows for j in steps]
            s[name] = {key:float(np.mean([c[key] for c in cal])) for key in
                       ("h1_covered","h1_sd","h1_nll","covered","nll","mae")}
        s["after5"] = {key:float(np.mean([r["calibration"][1]["weights"][key] for r in rows]))
                       for key in rows[0]["calibration"][1]["weights"]}
        if "probe" in rows[0]:
            s["probe"] = {key:float(np.mean([r["probe"]["errors"]["energy"][key] for r in rows]))
                          for key in ("mae","contrast_mae")}
        print(labels,m,np.round([s["within"]["mean"],s["within"]["by6"],s["exact"]["mean"],
            s["all"]["covered"],s["all"]["nll"],s["all"]["mae"],*s["within"]["ci95"]],3))
    return result


if __name__=="__main__":
    common = ("v010","fit","split","guard")
    panels = dict(pilot=KM,development=MISSIONS[:2],review=MISSIONS[2:])
    out = {key:summary(labels,common+ (("scale","residual","combined","fallback","bridge","shared","grouped","private")
                                      if key=="pilot" else ())) for key,labels in panels.items()}
    for k in (*KM,*MISSIONS,*CASES):
        out[k] = summary([k],common)
    out["sixth"] = sixth()
    out["matched"] = {}
    for m in ("shared","private","grouped"):
        out["matched"][m] = paired(np.array([a["within"]-b["within"] for k in KM
            for a,b in zip(read(OUT/"guard"/f"{k}.json"),read(OUT/m/f"{k}.json"))]))
    write(OUT/"summary.json",out)
