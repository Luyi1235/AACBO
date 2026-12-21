"""Offline audit: replay the recorded recommendations without running RCAIDE."""
import csv
import math
from statistics import mean,median
from unittest.mock import patch
from .c4_run import OUT, METHODS, INIT, BUDGET, TOTAL, path, read, manifest, job, record, propose

DEST=OUT/"analysis"


def save(name,rows):
    with (DEST/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(raw):
    j,r,x=raw["job"],raw["result"],raw["row"]["design"]
    assert job(x,j["uid"])==j and record(x,r)==raw["row"]
    assert r["fidelity"]=="Complex" and not r["flags"] and r["grid"]==[20,10]
    assert all(abs(kg-r["wing_kg"])<1e-6 for kg in r["wing_calls_kg"]) and r["wing_calls_kg"]
    legs=r["segments"]
    assert list(legs)==[q["tag"] for q in j["legs"]] and len(legs)==4
    for s in legs.values():
        assert s["ok"] and len(s["weights_s"])==9
        assert abs(math.fsum(w*p for w,p in zip(s["weights_s"],s["power_W"],strict=True))/3.6e6-s["terminal_kWh"])<1e-8
    assert abs(sum(s["terminal_kWh"] for s in legs.values())-r["objective_kWh"])<1e-8
    assert abs(sum(s["x_m"][-1]-s["x_m"][0] for s in legs.values())-102000)<1
    soc=min(min(s["soc"]) for s in legs.values())
    u=[v for s in legs.values() for side in ["left","right"] for v in s[side]]
    assert soc==r["min_soc"] and min(u)==r["throttle_min"] and max(u)==r["throttle_max"]
    assert r["feasible"]==(soc>=.65 and r["kg"]<=5670 and min(u)>=0 and max(u)<=1)


def replay(m,hist,raw):
    """Capture select()'s arguments and replay the chosen point with its original Sobol seed."""
    import numpy as np
    from aacbo.search import usability
    x=raw["row"]["design"]
    result={}
    def selected(g,history,best,cfg):
        rng=np.random.default_rng([cfg.seed,len(history)])
        winner=min((r for r in history if r["feasible"]),key=lambda r:r["objective"])
        counts={b:sum(r["design"]["branch"]==b for r in history) for b in g.space.branches}
        g.space.pool(rng,cfg.pool,{g.space.key(r["design"]) for r in history},limit=cfg.strata_limit,
                     incumbent=winner["design"],cap=(2*cfg.candidates+2)//3,visits=counts)
        posterior=g.fit(history,cfg.draws,int(rng.integers(2**31)))
        z=posterior.sample([x])
        J=z["terminal"][0]
        good=np.logical_and.reduce([z[k][0]<=0 for k in g.constraints])
        util=usability(g.space,[x],history)[0][0]
        score=float(util*np.mean(np.maximum(best-J,0)*good))
        assert abs(score-raw["detail"]["score"])<1e-7
        result.update(pred_J=J.mean(),sd_J=J.std(),pred_soc=.65-z["reserve"].mean(),
                      p_feasible=good.mean(),p_soc=(z["reserve"]<=0).mean(),p_improve=(J<best).mean(),
                      p_joint=((J<best)&good).mean(),score=score)
        if m=="AACBO":
            assert raw["detail"]["weights"]["terminal"]==[.5,.5]
            result["pred_kg"]=z["mass"].mean()
            result["pred_soc_delta"]=z["soc_delta"].mean()
        return x,raw["detail"]
    with patch("aacbo.search.select",selected):
        propose(m,hist)
    return result


def main():
    st=read(OUT/"status.json")
    meta=read(OUT/"manifest.json")
    assert st["state"]=="done" and st["codes"]==[0]*4 and manifest()==meta
    cache={}
    rows=[]
    summary=[]
    for m in METHODS:
        trace=read(OUT/f"trace_{m}.json")
        assert len(trace)==BUDGET and [r["design"] for r in trace[:INIT]]==meta["initial"]
        best=math.inf
        group=[]
        for i,row in enumerate(trace):
            p=path(m,i)
            if p not in cache:
                cache[p]=read(p)
                check(cache[p])
            raw=cache[p]
            assert row==raw["row"] and raw["job"]["uid"]==p.stem
            r=raw["result"]
            if row["feasible"]:
                best=min(best,row["objective"])
            d=dict(method=m,step=i+1,uid=p.stem,**row["design"],J=row["objective"],best=best,
                   feasible=int(row["feasible"]),issues="+".join(r["violations"]),soc=r["min_soc"],
                   kg=r["kg"],pack=r["pack_kg"],wing=r["wing_kg"],capacity=row["capacity"],
                   soc_T=r["terminal_soc_proxy"],soc_TQ=r["common_heat_soc_proxy"],
                   throttle=r["throttle_max"],seconds=raw["seconds"],selection_s=raw["selection_s"],
                   **{k:s["terminal_kWh"] for k,s in r["segments"].items()},
                   **dict.fromkeys("pred_J sd_J pred_soc p_feasible p_soc p_improve p_joint score pred_kg pred_soc_delta".split()))
            if i>=INIT:
                if m in METHODS[:2]:
                    d.update(replay(m,trace[:i],raw))
                else:
                    assert propose(m,trace[:i])[0]==row["design"]
            group.append(d)
        a=group[INIT:]
        win=min((d for d in group if d["feasible"]),key=lambda d:d["J"])
        sm=dict(method=m,step=win["step"],J=best,improvement_pct=100*(1-best/group[INIT-1]["best"]),
                post_feasible=sum(d["feasible"] for d in a),mean_best=mean(d["best"] for d in a),
                **{f"best_{k}":group[k-1]["best"] for k in (12,16,24,32,36,48)})
        for threshold in (.65,.655,.66):
            ok=[d for d in group if d["feasible"] and d["soc"]>=threshold]
            sm[f"soc_{threshold}"]=min(d["J"] for d in ok)
        for name in ("soc_T","soc_TQ"):
            sm[name]=min(d["J"] for d in group if d[name]>=.65 and d["kg"]<=5670)
        print(sm,flush=True)
        if m in METHODS[:2]:
            for block in (a,[d for d in a if not d["feasible"]]):
                print(m,len(block),{k:round(mean(d[k] for d in block),4) for k in
                                    ["pred_J","J","pred_soc","soc","sd_J","p_feasible","p_soc","p_improve","p_joint"]})
            if m=="AACBO":
                print("SOC optimism in pp: via J, via correction, mean abs mass error kg",
                      mean(100*(d["J"]-d["pred_J"])/d["capacity"] for d in a),
                      mean(100*(d["soc_T"]-d["soc"]-d["pred_soc_delta"]) for d in a),
                      mean(abs(d["kg"]-d["pred_kg"]) for d in a))
                print("below 65% by pp",median(100*(.65-d["soc"]) for d in a if not d["feasible"]))
        rows.extend(group)
        summary.append(sm)
    assert len(cache)==TOTAL
    DEST.mkdir(exist_ok=True)
    save("trajectories",rows)
    save("summary",summary)
    print("Verified",len(cache),"MDA calls,",len(rows),"trajectory entries.")


if __name__=="__main__":
    import os
    for lib in ("OMP","MKL","BLIS","NUMEXPR","OPENBLAS"):
        os.environ[lib+"_NUM_THREADS"]="1"
    main()
