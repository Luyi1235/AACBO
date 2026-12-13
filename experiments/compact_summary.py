"""Audit pilot outcomes, keeping the two missions in each seed block together."""
import json
import numpy as np
from experiments.compact import OUT, SOFTWARE, MISSIONS, SEEDS, case, setup, run, init


def load(label):
    rows = json.loads((OUT/f"{label}.json").read_text())
    assert [(r["label"],r["seed"]) for r in rows]==[(label,s) for s in SEEDS]
    graphs, _, obs, valid = setup(label)
    for r in rows:
        assert set(r["runs"])==set(graphs) and r["optimum"]==min(valid.values())
        assert len(set(r["train"]))==8 and set(r["train"])<=obs.keys()
        for a in r["runs"].values():
            assert len(set(a["ids"]))==12 and a["ids"][:4]==r["runs"]["compact"]["ids"][:4]
            assert a["values"]==[valid.get(i) for i in a["ids"]]
            assert a["hit"]==next((i for i,v in enumerate(a["values"],1)
                                   if v is not None and v<=r["optimum"]+1e-9),13)
    return rows


def replay(r):
    fresh = run((r["label"],r["seed"]))
    for m,a in fresh["runs"].items():
        a["seconds"] = r["runs"][m]["seconds"]
    assert json.loads(json.dumps(fresh))==r


def summarize(rows):
    modes = rows[0]["runs"].keys()
    draws = np.random.default_rng(7621).integers(len(SEEDS),size=(10000,len(SEEDS)))
    results = {}
    for m in modes:
        a = [r["runs"][m] for r in rows]
        result = results[m] = dict(seconds=float(np.median([x["seconds"] for x in a])),
                                   failures=sum(x["failures"] for x in a))
        for k in ("hit","mae","coverage","width","brier"):
            def scores(method):
                return np.array([v["hit"] if k=="hit" else v["pred"][k]
                                 for r in rows for v in [r["runs"][method]]])
            x = scores(m)
            d = scores("compact")-x
            boot = d.reshape(-1,len(SEEDS)).mean(axis=0)[draws].mean(axis=1)
            result[k] = dict(mean=float(x.mean()),compact_minus_control=float(d.mean()),
                             ci=np.quantile(boot,[.025,.975]).tolist(),
                             lower_same_higher=[int((np.sign(d)==v).sum()) for v in (-1,0,1)])
        for n in (6,8,12):
            gaps = [min(v for v in x["values"][:n] if v is not None)-r["optimum"]
                    for r,x in zip(rows,a) if any(v is not None for v in x["values"][:n])]
            result[str(n)] = dict(hits=sum(x["hit"]<=n for x in a),no_feasible=len(a)-len(gaps),
                                  gap=float(np.mean(gaps)) if gaps else None)
        if rows[0]["label"]=="local":
            points = case("local")[1]
            region = {i for i,p in enumerate(points) if p["branch"]=="geared"
                      and abs((p["rate"]+p["gear"]-1)/2-.81)<=.045}
            result["visit"] = [sum(bool(set(x["ids"][:n])&region) for x in a) for n in (4,8,12)]
        if m=="compact":
            result["weights"] = {node:{h:np.mean([[s[node][h]["weight"] for s in x["weights"]]
                        for x in a],axis=0).tolist() for h in hypotheses}
                        for node,hypotheses in a[0]["weights"][0].items()}
    return results


def report(labels, name):
    init()
    groups = [load(k) for k in labels]
    results = {}
    for label,rows in zip(labels,groups):
        replay(rows[0])
        results[str(label)] = summarize(rows)
        print(label, [(m,round(s["hit"]["mean"],3),s["12"]["hits"],s.get("visit"))
                      for m,s in results[str(label)].items()])
    if name=="flight":
        results["combined"] = summarize(sum(groups,[]))
        for m,s in results["combined"].items():
            print(m, np.round([s[k]["mean"] for k in ("mae","coverage","brier","hit")]+s["hit"]["ci"],5),
                  s["hit"]["lower_same_higher"],s["6"],s["8"],s["12"])
    (OUT/f"{name}_summary.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    import sys
    name = sys.argv[1]
    report({"software":SOFTWARE,"flight":MISSIONS}[name],name)
