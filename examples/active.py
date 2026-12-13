"""Small, paired integration check using archived full MDA responses."""
import json
from statistics import mean

from aacbo import Config, Optimizer
from experiments.campaign import HOLDOUT
from examples.otter import ROOT, adapt, parameters, problem


def lookup(x, call_id):
    key = (x["branch"], x["parallel"], x["speed"], x["climb"])
    i = HOLDOUT.index(key)
    row = json.loads((ROOT/f"results/native102/{i:03}.jsonl").read_text(encoding="utf-8"))
    if row["design"] != parameters(x):
        raise ValueError("Mismatch with simulator inputs")
    return adapt(row)


def run():
    folder = ROOT/"results/framework_v03"
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    for seed in range(20, 24):
        starts = []
        for name, sharing, draws, frozen in (
            ("average", "average", 0, False), ("one_step", "guarded", 0, False),
            ("frozen", "guarded", 8, True), ("adaptive", "guarded", 8, False)
        ):
            cfg = Config(initial=4, budget=10, draws=64, seed=seed, refine=0,
                         fantasies=draws, shortlist=5, freeze_guard=frozen)
            opt = Optimizer(problem(sharing, grid=True), cfg, revision="active-102-1")
            best = opt.run(lookup)
            starts.append([r["design"] for r in opt.history[:cfg.initial]])
            assert starts[-1] == starts[0]
            plans = [r["detail"]["plan"] for r in opt.history if "plan" in r["detail"]]
            eligible = [r["objective"] for r in opt.history if r["feasible"]]
            assert len({opt.graph.space.key(r["design"]) for r in opt.history}) == cfg.budget
            result = dict(seed=seed, best=best["objective"] if best else None,
                          mean_selection_s=mean(r["selection_s"] for r in opt.history[cfg.initial:]),
                          feasible=len(eligible), reranked=sum(p["chosen"] != 0 for p in plans),
                          gate_changes=sum(a["changed_fantasies"] for p in plans for a in p["alternatives"]),
                          history=opt.history)
            results.setdefault(name, []).append(result)
            print(seed, name, result["best"], result["reranked"], result["gate_changes"], flush=True)
    for name, runs in results.items():
        print(name, mean(r["best"] for r in runs if r["best"] is not None),
              mean(r["mean_selection_s"] for r in runs))
    (folder/"paired.json").write_text(json.dumps(results, indent=1, allow_nan=False), encoding="utf-8")
    return results


def summarize(results):
    summary = {}
    for name, runs in results.items():
        summary[name] = dict(
            final_kWh=[r["best"] for r in runs],
            mean_selection_s=mean(r["mean_selection_s"] for r in runs),
            reranked=sum(r["reranked"] for r in runs),
            guard_changed_in_fantasies=sum(r["gate_changes"] for r in runs))
    common, changed, differences = 0, 0, []
    for frozen, adaptive in zip(results["frozen"], results["adaptive"]):
        assert frozen["seed"] == adaptive["seed"]
        for a,b in zip(frozen["history"], adaptive["history"]):
            if "plan" not in a["detail"]:
                continue
            common += 1
            left, right = (r["detail"]["plan"]["alternatives"] for r in (a,b))
            assert [r["design"] for r in left] == [r["design"] for r in right]
            differences.extend(abs(x["total"]-y["total"]) for x,y in zip(left,right))
            if a["design"] != b["design"]:
                changed += 1
                break  # following steps would be conditioned on different histories
    summary["same_history"] = dict(steps=common, changed_choices=changed,
                                    max_score_delta=max(differences, default=None))
    path = ROOT/"results/framework_v03/summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    summarize(run())
