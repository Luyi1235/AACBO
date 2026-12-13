"""Paired analysis of the locked v0.6 study."""
import json
import numpy as np
from experiments.effects import OUT, MODES, MISSIONS, archive, truth


def summarize(rows, pairs):
    regular = [r for r in rows if "runs" in r]
    packs = [r for r in rows if "runs" not in r]
    assert [(r["km"],r["seed"]) for r in regular] == [(km,i) for km in MISSIONS for i in range(800,832)]
    assert len(packs)==8
    for km in MISSIONS:
        valid = truth(km)
        for r in regular:
            if r["km"]!=km:
                continue
            for run in r["runs"].values():
                keys = list(map(tuple,run["keys"]))
                assert len(set(keys))==12 and set(keys)<=archive(km).keys()
                values = [valid.get(k) for k in keys]
                assert values==run["values"]
                assert run["capped"]==next((i for i,v in enumerate(values,1)
                                             if v is not None and v<=min(valid.values())+1e-9),13)
    result = {}
    indices = np.random.default_rng(914).integers(32,size=(10000,32))

    def paired(fn, mode):
        x,y = [np.array([fn(r,m) for r in regular]) for m in (mode,"terms")]
        d = y-x
        boot = d.reshape(2,32).mean(axis=0)[indices].mean(axis=1)
        return dict(mean=float(x.mean()),by_km=x.reshape(2,32).mean(axis=1).tolist(),
                    terms_minus_control=float(d.mean()),ci=np.quantile(boot,[.025,.975]).tolist(),
                    wins_ties_losses=[int((np.sign(d)==s).sum()) for s in (-1,0,1)])

    def metric(name):
        return lambda r,m: np.mean([p["scores"][m][name] for p in r["pred"].values()])

    for m in MODES:
        s = result[m] = {k:paired(metric(k),m) for k in ("mae","coverage","width","brier","terminal","gap","soc")}
        s["calls"] = paired(lambda r,method:r["runs"][method]["capped"],m)
        runs = [r["runs"][m] for r in regular]
        s["hits"] = sum(r["hit"] is not None for r in runs)
        for n in (6,8,12):
            gap = [r[f"gap{n}"] for r in runs if r[f"gap{n}"] is not None]
            s[f"budget{n}"] = dict(no_feasible=len(runs)-len(gap),gap=float(np.mean(gap)) if gap else None)
        s["pack"] = [r["pred"]["pack"]["scores"][m]["mae"] for r in packs]
        selected = [p for p in pairs if p["mode"]==m]
        assert len(selected)==16
        s["switch_mae"] = float(np.mean([abs(p["mean"]-p["truth"]) for p in selected]))
        s["switch_covered"] = sum(p["interval"][0]<=p["truth"]<=p["interval"][1] for p in selected)
        print(m, "MAE, interval, calls, interval, hits, gaps, switch",np.round(
            [s["mae"]["mean"],*s["mae"]["ci"],s["calls"]["mean"],*s["calls"]["ci"],s["hits"],
             s["budget6"]["gap"],s["budget8"]["gap"],s["switch_mae"]],5))
    return result


if __name__=="__main__":
    content = [json.loads((OUT/f"{name}.json").read_text()) for name in ("check","switch")]
    (OUT/"summary.json").write_text(json.dumps(summarize(*content),indent=2,allow_nan=False),encoding="utf-8")
