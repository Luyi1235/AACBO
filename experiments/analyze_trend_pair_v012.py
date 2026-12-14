"""Verify completed Windows replay against the archive and v0.11 stage 3."""
import argparse
from pathlib import Path

import numpy as np

from experiments.validate_trend_pair_v012 import (
    BUDGET, INITIAL, MODES, OUT, ROOT, STRUCTURES, _manifest, _summarize, _validate_runs,
)


def analyze(root, previous):
    from experiments.validate_v011 import ROUTES, SEEDS, data, plan, read, write

    def require(condition, context):
        if not condition:
            raise ValueError(context)

    config = plan()
    require(read(root / "manifest.json") == _manifest(config), "Manifest mismatch")
    expected = {root / str(route) / f"{seed}.json" for route in ROUTES for seed in SEEDS}
    require(set(root.glob("*/*.json")) == expected, "Unexpected or missing checkpoints")
    histories = {m: {} for m in MODES}
    mismatches = []
    for route in ROUTES:
        _, points, _, _, _, valid = data(route)
        optimum = min(valid.values())
        fraction = config["folds"][str(route)]["fraction"]
        for seed in SEEDS:
            row = read(root / str(route) / f"{seed}.json")
            old = read(previous / str(route) / f"{seed}.json")
            key = (route, seed)
            for field, value in dict(label=route, seed=seed, optimum=optimum,
                                     fraction=fraction, grid_size=len(points)).items():
                require(row[field] == value, (key, field))
            _validate_runs(row["runs"], len(points), valid, optimum)
            for mode, run in row["runs"].items():
                values = [valid[i] for i in run["ids"] if i in valid]
                require(all(np.isfinite(values)), (key, mode, "nonfinite objective"))
                histories[mode][key] = run
                if mode in ("shared_cv", "private_cv", "guard_cv"):
                    ref = old["runs"][mode]
                    weights = [{name: details["weight"] for name, details in step.items()}
                               for step in run["terminal_weights"]]
                    if (old["fraction"] != fraction or old["optimum"] != optimum
                            or [valid.get(i) for i in run["ids"]] != ref["values"]
                            or run["ids"] != ref["ids"] or weights != ref["weights"]
                            or run["within005"] != ref["within"] or run["exact"] != ref["exact"]):
                        mismatches.append(dict(route=route, seed=seed, mode=mode,
                                               ids_v011=ref["ids"], ids_v012=run["ids"]))

    summary = read(root / "summary.json")
    recomputed = _summarize(root, ROUTES, SEEDS, read, lambda path, payload: None)
    require(summary == recomputed, "Summary mismatch")
    require(summary["n_trajectories"] == 960, "Unexpected trajectory count")

    def stats(rows):
        feasible = [r for r in rows if r["final_best"] is not None]
        times = [r["selection_s"] for r in rows]
        return dict(
            first005=float(np.mean([r["within005"] for r in rows])),
            hit6=sum(r["within005"] <= 6 for r in rows),
            hit12=sum(r["within005"] <= BUDGET for r in rows),
            exact_mean=float(np.mean([r["exact"] for r in rows])),
            exact_hits=sum(r["exact"] <= BUDGET for r in rows),
            best_kwh=float(np.mean([r["final_best"] for r in feasible])) if feasible else None,
            regret_kwh=float(np.mean([r["final_regret"] for r in feasible])) if feasible else None,
            no_feasible=len(rows) - len(feasible),
            feasible_evals=sum(r["feasible_count"] for r in rows),
            selection_mean_s=float(np.mean(times)),
            selection_median_s=float(np.median(times)),
            selection_p95_s=float(np.percentile(times, 95)),
        )

    output = dict(blocks=len(expected), trajectories=summary["n_trajectories"],
                  v011_baselines_compared=len(expected) * 3, v011_mismatches=mismatches,
                  modes={})
    for mode, records in histories.items():
        rows = list(records.values())
        independent = histories["private_cv"]
        negative = [k for k, v in records.items() if v["within005"] > independent[k]["within005"]]
        regret_worse = [k for k, v in records.items()
                        if independent[k]["final_regret"] is not None
                        and (v["final_regret"] is None
                             or v["final_regret"] > independent[k]["final_regret"] + 1e-9)]
        output["modes"][mode] = dict(
            **stats(rows),
            per_route={str(k): stats([records[k, s] for s in SEEDS]) for k in ROUTES},
            slower_than_private=negative, worse_regret_than_private=regret_worse,
            missed_near_optimal=[k for k, v in records.items() if v["within005"] > BUDGET],
            missed_exact=[k for k, v in records.items() if v["exact"] > BUDGET],
            worst_regret=max((v["final_regret"], *k) for k, v in records.items()
                             if v["final_regret"] is not None) if any(
                                 v["final_regret"] is not None for v in rows) else None,
            weights_before_evaluation={
                str(j + INITIAL + 1): {
                    name: float(np.mean([r["terminal_weights"][j][name]["weight"] for r in rows]))
                    for name in STRUCTURES[mode]}
                for j in range(BUDGET - INITIAL)},
        )
    write(root / "analysis.json", output)
    print(f"Verified {len(expected)} blocks, {summary['n_trajectories']} trajectories, "
          f"{len(mismatches)} v0.11 baseline mismatches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--v011-stage3", type=Path,
                        default=ROOT / "results" / "validation_v011" / "stage3")
    args = parser.parse_args()
    analyze(args.output, args.v011_stage3)
