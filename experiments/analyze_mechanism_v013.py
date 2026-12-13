"""Integrity checks and paired statistical analysis for v0.13."""
import argparse
import numpy as np
from pathlib import Path

from experiments.validate_mechanism_v013 import (
    BUDGET, MODES, OUT, ROOT, SEEDS, STRUCTURES, TASKS, _manifest,
    _validate_runs, data, plan, read, summarize, write,
)


def analyze(root=OUT):
    root = Path(root)
    config = plan()
    if read(root / "manifest.json") != _manifest(config):
        raise ValueError("v0.13 manifest mismatch")
    expected = {
        root / task / f"{seed}.json"
        for task in TASKS for seed in SEEDS
    }
    actual = set(root.glob("*/*.json"))
    if actual != expected:
        missing = len(expected - actual)
        unexpected = len(actual - expected)
        raise ValueError(f"Checkpoint set mismatch: missing={missing}, unexpected={unexpected}")

    integrity = dict(blocks=0, trajectories=0, paired_initial_sets=0,
                     duplicate_free_trajectories=0, feasible_grid_points=0)
    for task in TASKS:
        graph, points, bank, lookup, observations, feasible = data(task)
        optimum = float(min(feasible.values()))
        for seed in SEEDS:
            path = root / task / f"{seed}.json"
            row = read(path)
            metadata = dict(
                task=task, seed=seed, optimum=optimum, grid_size=len(points),
                feasible_grid=len(feasible), budget=BUDGET, initial=4, draws=128,
                revision="validation-v013-physical-mechanism-heterogeneity",
            )
            if any(row.get(k) != v for k, v in metadata.items()):
                raise ValueError(f"Metadata mismatch: {task}/{seed}")
            _validate_runs(row["runs"], len(points), feasible, optimum)
            first = None
            for mode in MODES:
                run = row["runs"][mode]
                ids = run["ids"]
                if any(i not in range(len(points)) for i in ids):
                    raise ValueError(f"Out-of-grid index: {task}/{seed}/{mode}")
                for index in ids:
                    observed = observations[index]
                    if not np.isfinite(observed[graph.objective]):
                        raise ValueError(f"Non-finite objective: {task}/{seed}/{mode}")
                    expected_feasible = all(observed[name] <= 0.0 for name in graph.constraints)
                    if expected_feasible != (index in feasible):
                        raise ValueError(f"Feasibility mismatch: {task}/{seed}/{mode}/{index}")
                if first is None:
                    first = ids[:4]
                elif ids[:4] != first:
                    raise ValueError(f"Unpaired initial designs: {task}/{seed}/{mode}")
                for j, index in enumerate(ids):
                    if graph.space.key(points[index]) not in lookup:
                        raise ValueError(f"Unknown design: {task}/{seed}/{mode}/{j}")
            integrity["blocks"] += 1
            integrity["trajectories"] += len(MODES)
            integrity["paired_initial_sets"] += 1
            integrity["duplicate_free_trajectories"] += len(MODES)
            integrity["feasible_grid_points"] += len(feasible)

    result = summarize(root)
    summary_path = root / "summary.json"
    if not summary_path.exists() or read(summary_path) != result:
        raise ValueError("Summary does not match the raw checkpoints")
    analysis = dict(
        protocol="v0.13 pre-registered synthetic physical mechanism heterogeneity",
        integrity=integrity,
        statistics=result,
        interpretation_limits=[
            "All responses are analytical synthetic data, not RCAIDE or flight-test results.",
            "The seven tasks and coefficient values were fixed before optimization.",
            "The experiment tests terminal-energy sharing; other learned nodes retain their existing policies.",
            "Bootstrap intervals resample the 24 paired seeds while keeping the seven task definitions fixed.",
            "Results do not establish transfer to a different airframe or an unmodelled physical regime.",
        ],
    )
    write(root / "analysis.json", analysis)
    print(
        f"Verified {integrity['blocks']} paired blocks and "
        f"{integrity['trajectories']} trajectories."
    )
    for mode, item in result["methods"].items():
        print(
            mode, round(item["first005"], 3),
            "hit6=", item["hit6"], "/", integrity["blocks"],
            "delta(shared)=", item.get("delta_vs_shared", {}).get("mean"),
            "slower(private)=", round(item["slower_than_private_rate"], 3),
        )
    return analysis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    analyze(args.output)
