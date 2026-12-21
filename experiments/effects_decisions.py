"""Post hoc: replay the first divergent decision with one changed mechanism."""
import json
from collections import Counter

from aacbo import Config, Graph, Optimizer
from aacbo.search import select
from experiments.effects import OUT, archive, design, graph, init, key


def swap(base, target, name):
    paths = {branch: [target.specs[name] if n.name == name else n for n in path]
             for branch, path in base.paths.items()}
    return Graph(base.space, paths, base.objective, base.constraints)


def replay(row, control):
    km, seed = row["km"], row["seed"]
    a, b = (row["runs"][m] for m in (control, "terms"))
    stop = min(a["capped"], b["capped"])
    step = next((i for i, (x, y) in enumerate(zip(a["keys"], b["keys"])) if x != y), None)
    if step is None or step >= stop:
        return None
    assert step >= 4 and a["values"][:step] == b["values"][:step]
    history = [dict(design=design(k), values=archive(km)[tuple(k)]["values"],
                    status="complete", feasible=v is not None, objective=v)
               for k, v in zip(a["keys"][:step], a["values"][:step])]
    best = min((r["objective"] for r in history if r["feasible"]), default=None)
    cfg = Config(seed=seed, initial=4, budget=12, refine=0, draws=128)
    base, target = graph(km, control), graph(km, "terms")

    def choice(g):
        return list(key(select(g, history, best, cfg)[0]))

    left, right = choice(base), choice(target)
    assert left == a["keys"][step] and right == b["keys"][step]
    swaps = {name: choice(swap(base, target, name)) for name in target.specs}
    return dict(km=km, seed=seed, control=control, call=step+1, incumbent=best,
                left=left, right=right, swaps=swaps, left_energy=a["values"][step],
                right_energy=b["values"][step], hit_delta=b["capped"]-a["capped"])


def rollout(row, control, name):
    km, seed = row["km"], row["seed"]
    g = swap(graph(km, control), graph(km, "terms"), name)
    opt = Optimizer(g, Config(seed=seed, initial=4, budget=12, refine=0, draws=128),
                    revision="posthoc-v06")
    opt.run(lambda x, i: archive(km)[key(x)])
    keys = [list(key(r["design"])) for r in opt.history]
    target = row["runs"]["terms"]
    assert keys[:4] == target["keys"][:4]
    hit = next((i for i, r in enumerate(opt.history, 1)
                if r["feasible"] and r["objective"] <= row["optimum"]+1e-9), 13)
    return dict(km=km, seed=seed, keys=keys, capped=hit, delta=hit-target["capped"])


def main():
    init()
    runs = [r for r in json.loads((OUT/"check.json").read_text()) if "runs" in r]
    results = {}
    for mode in ("within", "all", "grouped"):
        rows = [x for r in runs if (x := replay(r, mode)) is not None]
        matches = Counter(name for r in rows for name, point in r["swaps"].items()
                          if point == r["right"])
        stats = dict(total=len(runs), divergent=len(rows), matches=dict(matches),
                     earlier=sum(r["hit_delta"] < 0 for r in rows),
                     later=sum(r["hit_delta"] > 0 for r in rows),
                     control_infeasible=sum(r["left_energy"] is None for r in rows),
                     terms_infeasible=sum(r["right_energy"] is None for r in rows))
        print(mode, stats)
        results[mode] = dict(stats=stats, rows=rows)
    for mode, name in (("within", "terminal"), ("all", "gap")):
        full = [rollout(r, mode, name) for r in runs]
        stats = dict(calls=sum(r["capped"] for r in full)/len(full),
                     same_hit=sum(r["delta"] == 0 for r in full),
                     same_path=sum(r["keys"] == ref["runs"]["terms"]["keys"]
                                   for r, ref in zip(full, runs)))
        results[mode]["rollout"] = dict(node=name, stats=stats, rows=full)
        print(mode, name, stats)
    (OUT/"decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
