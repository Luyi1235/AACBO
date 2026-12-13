"""Validate archived decisions and bootstrap matched seeds across missions."""
import json

import numpy as np

from experiments.early import ARCHIVE, MISSIONS, OUT, SEEDS, init, setup


def read(km, studies):
    refs = json.loads((ARCHIVE/f"{km}.json").read_text())
    _,points,_,_,_,valid = setup(km)
    assert len(refs)==len(SEEDS)
    rows = [dict(km=km,seed=s,runs={},optimum=min(valid.values())) for s in SEEDS]
    for study in studies:
        records = json.loads((OUT/study/f"{km}.json").read_text())
        assert len(records)==len(rows)
        for r,row,ref in zip(records,rows,refs):
            assert (r["km"],r["seed"],r["optimum"])==(km,row["seed"],row["optimum"])
            initial = ref["runs"]["adaptive"]["ids"][:4]
            for m,a in r["runs"].items():
                ids = a["ids"]
                assert len(ids)==len(set(ids))==(6 if study=="diagnosis" else 12)
                assert ids[:4]==initial and all(0<=i<len(points) for i in ids)
                assert a["values"]==[valid.get(i) for i in ids]
                assert a["hit"]==next((j for j,i in enumerate(ids,1)
                                       if valid.get(i,np.inf)<=row["optimum"]+1e-9),13)
                if m in ("v07","v09"):
                    ref_run = ref["runs"]["v07" if m=="v07" else "adaptive"]
                    assert ids==ref_run["ids"][:len(ids)]
                    if "pred" in a:
                        np.testing.assert_allclose(list(a["pred"].values()),list(ref_run["pred"].values()))
                assert a["fixed"][0]["chosen"]==ids[4]
                assert m not in row["runs"]
                row["runs"][m] = a
    return rows


def stats(rows, candidate):
    boot = np.random.default_rng(314).integers(len(SEEDS),size=(10000,len(SEEDS)))
    data,summary = {},{}
    for m in rows[0]["runs"]:
        runs = [r["runs"][m] for r in rows]
        s = summary[m] = {}
        metrics = data[m] = {}
        hits = np.array([a["hit"] for a in runs])
        length = len(runs[0]["ids"])
        s["hits"] = {n:int((hits<=n).sum()) for n in (4,5,6,8,12) if n<=length}
        metrics["by6"] = (hits<=6).astype(float)
        if length==12:
            metrics["hit"] = hits
            metrics["within005"] = np.array([next((j for j,v in enumerate(a["values"],1)
                if v is not None and v<=1.005*r["optimum"]),13) for r,a in zip(rows,runs)])
            for key in ("mae","coverage","width","brier"):
                metrics[key] = np.array([a["pred"][key] for a in runs])
        for j in (0,1):
            fixed = [a["fixed"][j] for a in runs]
            pending = [x for x in fixed if x["rank"] is not None]
            names = ("terminal_mae","terminal_sd","energy_mae","energy_sd","p_feas","brier")
            s[f"fixed_{j+5}"] = dict(
                pending=len(pending),first=sum(x["rank"]==1 for x in pending),
                rank=float(np.mean([x["rank"] for x in pending])),
                selected_feasible=sum(x["feasible"] for x in fixed),
                improvement=sum(x["improving"] for x in fixed),
                optimum_p=float(np.mean([x["optimum"][4] for x in pending])),
                **dict(zip(names,np.mean([x["average"] for x in fixed],axis=0).tolist())))
    for m,metrics in data.items():
        for k,x in metrics.items():
            d = data[candidate][k]-x
            avg = d.reshape(-1,len(SEEDS)).mean(axis=0)[boot].mean(axis=1)
            summary[m][k] = dict(mean=float(x.mean()),candidate_minus_control=float(d.mean()),
                                 ci95=np.quantile(avg,[.025,.975]).tolist(),
                                 lower_same_higher=[int((np.sign(d)==j).sum()) for j in (-1,0,1)])
    return summary


if __name__=="__main__":
    init()
    result = {}
    for label,studies,candidate,missions in (
            ("diagnosis",["diagnosis"],"v09",MISSIONS),
            ("pilot",["polar"],"polar",MISSIONS[:2]),
            ("comparison",["anchored","controls","free"],"corrected",MISSIONS),
            ("simple",["anchored","free_controls","free"],"free",MISSIONS)):
        groups = {km:read(km,studies) for km in missions}
        subset = {str(k):[k] for k in missions}
        if len(missions)>2:
            subset.update(development=missions[:2],other=missions[2:])
        subset["all"] = missions
        result[label] = {n:stats([r for k in keys for r in groups[k]],candidate)
                         for n,keys in subset.items()}
        for m,s in result[label]["all"].items():
            print(label,m,list(s["hits"].values()),np.round([s[f"fixed_{i}"]["rank"] for i in (5,6)]
                  + [s[k]["mean"] for k in ("hit","within005","mae","coverage") if k in s]
                  + s.get("hit",{}).get("ci95",[]),4))
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
