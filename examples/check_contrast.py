"""Offline wiring check: hide both matched packs, fit other packs, predict the switch."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from examples.otter import ROOT, adapt, parameters, problem


def check(policies=("auto", "average", 0., 1.), output="framework_v02/contrast.json"):
    source = ROOT/"results/native102"
    train, matched = [], {}
    for file in sorted(source.glob("*.jsonl")):
        row = json.loads(file.read_text(encoding="utf-8"))
        d = row["design"]
        if d["speed"] > 70:
            continue
        x = dict(branch=d["plane"], parallel=d["parallel"], speed=d["speed"], climb=d["climb"])
        if d != parameters(x):
            raise ValueError(f"Task mismatch in {file}")
        if (x["branch"], x["parallel"]) in (("nmc", 125), ("lfp", 200)):
            matched.setdefault((x["speed"], x["climb"]), {})[x["branch"]] = (x, row)
        else:
            train.append(dict(design=x, status="complete", values=adapt(row)["values"]))
    if len(train) != 36 or len(matched) != 6:
        raise ValueError("Expected 36 training designs and 6 holdout pairs")
    results = {}
    for policy in policies:
        graph = problem(policy)
        p = graph.fit(train, 1024, 271)
        rows = []
        for (speed, climb), pair in matched.items():
            a, ra = pair["nmc"]
            b, rb = pair["lfp"]
            assert abs(ra["zfw"]-rb["zfw"]) < 1e-6
            delta = p.contrast(a, b)
            true = dict(energy=(rb["depletion_Wh"]-ra["depletion_Wh"])/1000,
                        reserve=ra["min_soc"]-rb["min_soc"])
            for name, truth in true.items():
                samples = delta[name]
                lo, hi = np.quantile(samples, [.05, .95])
                rows.append(dict(speed=speed, climb=climb, output=name, true=truth,
                                 mean=float(samples.mean()), lo=float(lo), hi=float(hi)))
        summary = {}
        for name in ("energy", "reserve"):
            selected = [r for r in rows if r["output"] == name]
            summary[name] = dict(mae=float(np.mean([abs(r["mean"]-r["true"]) for r in selected])),
                                 covered=sum(r["lo"] <= r["true"] <= r["hi"] for r in selected),
                                 mean_width=float(np.mean([r["hi"]-r["lo"] for r in selected])))
        print(policy, summary)
        results[str(policy)] = dict(summary=summary, pairs=rows,
                                     rho={k: m.rho for k,m in p.models.items()},
                                     weights={k: m.weights.tolist() for k,m in p.models.items()})
        if any(m.audit for m in p.models.values()):
            results[str(policy)]["audit"] = {k: m.audit for k,m in p.models.items() if m.audit}
        if any(n.local for n in graph.specs.values()):
            results[str(policy)]["local_weights"] = [
                dict(design=x, weights=p.local_weights(x)) for pair in matched.values() for x, _ in pair.values()]
    path = ROOT/"results"/output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(1):
        check()
