"""Check the paired histories and report results for each archive and split."""
import json
import numpy as np

from experiments.trend import OUT, MISSIONS, MODES, SEEDS, init, run, setup


def validated(km):
    rows = json.loads((OUT/f"{km}.json").read_text())
    assert [(r["km"],r["seed"]) for r in rows]==[(km,i) for i in SEEDS]
    _,pts,_,_,obs,valid = setup(km)
    for r in rows:
        assert set(r["runs"])==set(MODES) and r["optimum"]==min(valid.values())
        assert len(set(r["train"]))==8 and set(r["train"])<=obs.keys()
        for a in r["runs"].values():
            assert len(set(a["ids"]))==12 and all(0<=i<len(pts) for i in a["ids"])
            assert a["ids"][:4]==r["runs"]["adaptive"]["ids"][:4]
            assert a["values"]==[valid.get(i) for i in a["ids"]]
            assert a["hit"]==next((i for i,v in enumerate(a["values"],1)
                                   if v is not None and v<=r["optimum"]+1e-9),13)
    assert json.loads(json.dumps(run((km,SEEDS[0]))))==rows[0]
    return rows


def summarize(rows):
    boot = np.random.default_rng(314).integers(len(SEEDS),size=(10000,len(SEEDS)))
    result = {}
    for m in MODES:
        runs = [r["runs"][m] for r in rows]
        s = result[m] = {}
        for k in ("hit","mae","coverage","width","brier"):
            def scores(mode):
                return np.array([v["hit"] if k=="hit" else v["pred"][k]
                                 for r in rows for v in [r["runs"][mode]]])
            x = scores(m)
            d = scores("adaptive")-x
            diff = d.reshape(-1,len(SEEDS)).mean(axis=0)[boot].mean(axis=1)
            s[k] = dict(mean=float(x.mean()),adaptive_minus_control=float(d.mean()),
                        ci=np.quantile(diff,[.025,.975]).tolist(),
                        lower_same_higher=[int((np.sign(d)==j).sum()) for j in (-1,0,1)])
        for n in (6,8,12):
            gaps = [min(v for v in a["values"][:n] if v is not None)-r["optimum"]
                    for r,a in zip(rows,runs) if any(v is not None for v in a["values"][:n])]
            s[str(n)] = dict(hits=sum(x["hit"]<=n for x in runs), no_feasible=len(rows)-len(gaps),
                             gap=float(np.mean(gaps)) if gaps else None)
        if m=="adaptive":
            s["weights"] = {node:{name:np.mean([[a[node][name]["weight"] for a in v["weights"]]
                                       for v in runs],axis=0).tolist() for name in candidates}
                            for node,candidates in runs[0]["weights"][0].items()}
    return result


if __name__=="__main__":
    init()
    groups = {km:validated(km) for km in MISSIONS}
    result = {str(k):summarize(v) for k,v in groups.items()}
    for name,labels in (("development",MISSIONS[:2]),("other",MISSIONS[2:]),("all",MISSIONS)):
        result[name] = summarize([r for k in labels for r in groups[k]])
        for m,s in result[name].items():
            print(name,m,np.round([s[k]["mean"] for k in ("mae","coverage","hit")]+s["hit"]["ci"],4),
                  s["12"]["hits"])
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
