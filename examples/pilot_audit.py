"""Verify persisted trajectories against the response source; bootstrap paired seed blocks."""
import hashlib
import json
from pathlib import Path

import numpy as np

from examples.pilot import OUT, SHIFTS, MODES, case


def read(label):
    rows = json.loads((OUT/f"check_{label}.json").read_text())
    if [r["seed"] for r in rows] != list(range(200,224)):
        raise ValueError("Missing or duplicate seed")
    graph, data, init, budget = case(label,"private")
    names = ("branch","x") if label in SHIFTS else ("branch","parallel","speed","climb")
    valid = {}
    for k, response in data.items():
        if "values" in response:
            obs = graph.observed(dict(zip(names,k)),response["values"])
            if all(obs[c] <= 0 for c in graph.constraints):
                valid[k] = obs[graph.objective]
    best = min(valid.values())
    for row in rows:
        assert row["optimum"] == best and len(valid) == row["feasible"]
        assert set(row["runs"]) == set(MODES) | (set() if label in SHIFTS else {"fixed","guarded","average","pooled"})
        for r in row["runs"].values():
            assert r["keys"][:init] == row["runs"]["private"]["keys"][:init]
            keys = list(map(tuple,r["keys"]))
            assert len(set(keys)) == len(keys) == budget and set(keys) <= data.keys()
            assert r["failures"] == sum("values" not in data[k] for k in keys)
            assert r["values"] == [valid.get(k) for k in keys]
            hit = next((i for i,k in enumerate(keys,1) if valid.get(k,np.inf) <= best+1e-9),None)
            assert hit == r["hit"] and r["capped"] == (hit or budget+1)
            values = [valid[k] for k in keys if k in valid]
            assert r["gap"] == (min(values)-best if values else None)
    return rows


def summarize(blocks):
    samples = np.random.default_rng(20261213).integers(24,size=(10000,24))
    out = {}
    for mode in blocks[0][0]["runs"]:
        runs = [r["runs"][mode] for block in blocks for r in block]
        a = out[mode] = dict(n=len(runs), hits=sum(r["hit"] is not None for r in runs),
                             no_feasible=sum(r["gap"] is None for r in runs),
                             failures=sum(r["failures"] for r in runs))
        if "visit" in runs[0]:
            a["unvisited"] = sum(r["visit"] is None for r in runs)
        for metric in ("gap","capped"):
            x = np.array([[r["runs"][mode][metric] for r in block] for block in blocks],float)
            y = np.array([[r["runs"]["reserve"][metric] for r in block] for block in blocks],float)
            if not np.isfinite([x,y]).all():
                a[metric] = None
                continue
            d = y-x
            boot = d.mean(axis=0)[samples].mean(axis=1)
            a[metric] = dict(mean=float(x.mean()), reserve_minus_control=float(d.mean()),
                             ci95=np.quantile(boot,[.025,.975]).tolist(),
                             wins_ties_losses=[int((np.sign(d)==i).sum()) for i in (-1,0,1)])
    return out


def audit():
    aircraft = ("95","102","105","108")
    rows = {label:read(label) for label in (*SHIFTS,*aircraft)}
    summary = {label:summarize([block]) for label,block in rows.items()}
    for key,labels,metric in (("positive",("strong","left","narrow","wide"),"gap"),
                              ("aircraft",aircraft,"capped")):
        summary[key] = summarize([rows[k] for k in labels])
        print(key, {m:(round(v[metric]["mean"],4),np.round(v[metric]["ci95"],4).tolist())
                    for m,v in summary[key].items()})
    print("108", rows["108"][0]["feasible"],rows["108"][0]["optimum"])
    files = [*OUT.glob("check_*.json"),*OUT.glob("native108/*.jsonl"),OUT/"protocol.md"]
    files.extend((OUT/"online107").glob("*.json*"))
    root = Path(__file__).resolve().parents[1]
    files.extend((root/"aacbo").glob("*.py"))
    files.extend((root/"examples").glob("*.py"))
    files.extend((root/"experiments"/f"{m}.py") for m in ("campaign","electric","atr"))
    for km in aircraft[:-1]:
        files.extend((root/f"results/native{km}").glob("*.jsonl"))
    hashes = {f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    for name, data in (("summary",summary),("manifest",hashes)):
        (OUT/f"{name}.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    audit()
