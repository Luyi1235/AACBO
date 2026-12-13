"""Matched-history counterfactuals. No change to the acquisition function."""
from dataclasses import replace
import json
import sys

from aacbo import Config, Graph
from aacbo.search import select
from experiments.compact import OUT, MISSIONS, SOFTWARE, case, setup, init


def disconnect(graph, names):
    paths = {b:[replace(n,compact="private") if n.name in names and n.name in graph.specs else n
                for n in path] for b,path in graph.paths.items()}
    return Graph(graph.space,paths,graph.objective,graph.constraints)


def diagnose(label):
    _, points, bank, _ = case(label)
    graphs, lookup, _, valid = setup(label)
    base = graphs["compact"]
    alternatives = {k:disconnect(base,{k}) for k in base.specs}
    rows = json.loads((OUT/f"{label}.json").read_text())
    records = []
    for r in rows:
        cfg = Config(seed=r["seed"],initial=4,budget=12,refine=0,draws=128)
        a,b = (r["runs"][m] for m in ("compact","private"))
        first = next((j for j,(x,y) in enumerate(zip(a["ids"],b["ids"])) if x!=y),12)
        if first>=min(a["hit"],b["hit"],12):
            continue
        hist = [dict(design=points[i],values=bank[i].get("values",{}),
                     status=bank[i].get("status","complete"),feasible=i in valid,
                     objective=valid.get(i)) for i in a["ids"][:first]]
        best = min((x["objective"] for x in hist if x["feasible"]),default=None)

        def choose(g):
            x,_ = select(g,hist,best,cfg)
            return lookup[g.space.key(x)]

        left,right = choose(base),choose(graphs["private"])
        assert (left,right)==(a["ids"][first],b["ids"][first])
        records.append(dict(seed=r["seed"],call=first+1,compact=left,private=right,
                            compact_energy=valid.get(left),private_energy=valid.get(right),
                            compact_minus_private_hit=a["hit"]-b["hit"],
                            dropped={k:choose(g) for k,g in alternatives.items()}))
    counts = {k:sum(r["dropped"][k]==r["private"] for r in records) for k in alternatives}
    print(label,len(records),counts)
    return dict(first_differences=len(records),matches=counts,records=records)


if __name__=="__main__":
    init()
    name = sys.argv[1]
    labels = {"flight":MISSIONS,"software":SOFTWARE}[name]
    result = {label:diagnose(label) for label in labels}
    (OUT/f"{name}_decisions.json").write_text(json.dumps(result,indent=2,allow_nan=False))
