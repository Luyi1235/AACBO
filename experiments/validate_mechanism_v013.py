"""Paired v0.13 synthetic physical-mechanism heterogeneity experiment.

The experiment is analytical only: no RCAIDE calls, flight-cache reads or holdout
access. Run on the Windows workstation after the CI smoke tests pass.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import scipy
from aacbo import Config, Optimizer
from experiments.mechanism_v013 import (
    BUDGET, DRAWS, INITIAL, MODES, PACKS, RESIDUAL_FRACTION, REVISION,
    SEEDS, SPEED, CLIMB, STRUCTURES, TASKS, TASK_DEFINITIONS, data, graphs, grid,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "validation_v013" / "mechanisms"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _score(ids, feasible, optimum, budget):
    values = [feasible.get(i) for i in ids]

    def hit(ratio):
        return next((j for j, value in enumerate(values, 1)
                     if value is not None and value <= optimum * ratio + 1e-9), budget + 1)

    best = min((v for v in values if v is not None), default=None)
    first_feasible = next((j for j, value in enumerate(values, 1) if value is not None), budget + 1)
    return dict(
        first_feasible=first_feasible,
        within005=hit(1.005),
        exact=hit(1.0),
        final_best=None if best is None else float(best),
        final_regret=None if best is None else float(best - optimum),
        feasible_count=sum(v is not None for v in values),
    )


def _validate_runs(runs, size, feasible, optimum, budget=BUDGET, initial=INITIAL):
    if set(runs) != set(MODES):
        raise ValueError("Missing or unexpected v0.13 methods")
    starts = []
    for mode in MODES:
        run = runs[mode]
        ids = run["ids"]
        if (len(ids) != budget
                or any(type(i) is not int or not 0 <= i < size for i in ids)
                or len(set(ids)) != budget):
            raise ValueError(f"Invalid trajectory ({mode})")
        starts.append(ids[:initial])
        for key, value in _score(ids, feasible, optimum, budget).items():
            if run.get(key) != value:
                raise ValueError(f"Corrupt score ({mode}/{key})")
        weights = run["terminal_weights"]
        if len(weights) != budget - initial:
            raise ValueError(f"Incomplete terminal weight history ({mode})")
        for step in weights:
            if set(step) != set(STRUCTURES[mode]):
                raise ValueError(f"Unexpected terminal hypotheses ({mode})")
            probabilities = [item["weight"] for item in step.values()]
            details = list(step.values())
            if (not all(math.isfinite(item["weight"]) and 0 <= item["weight"] <= 1
                        and math.isfinite(item["prior"]) and item["prior"] > 0
                        and math.isfinite(item["log_evidence"]) for item in details)
                    or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-12)):
                raise ValueError(f"Invalid posterior weights/evidence ({mode})")
        if not math.isfinite(run["selection_s"]) or run["selection_s"] < 0:
            raise ValueError(f"Invalid selection time ({mode})")
    if any(start != starts[0] for start in starts[1:]):
        raise ValueError("Methods do not share the same initial designs")


def replay_block(task, seed, budget=BUDGET, draws=DRAWS):
    """Run all sharing controls on one fixed task/seed pair."""
    graph0, points, bank, lookup, _, feasible = data(task)
    if not feasible:
        raise ValueError(f"No feasible synthetic design: {task}")
    optimum = float(min(feasible.values()))
    initial = min(INITIAL, budget)
    if initial < 2 or budget <= initial:
        raise ValueError("Budget must exceed at least two initial evaluations")
    cfg = Config(seed=int(seed), initial=initial, budget=budget, draws=draws,
                 pool=32, refine=0, strata_limit=84)
    runs = {}
    for mode in MODES:
        graph = graphs()[mode]
        opt = Optimizer(graph, cfg, revision=REVISION)
        opt.run(lambda p, i: bank[lookup[graph0.space.key(p)]])
        ids = [lookup[graph0.space.key(row["design"])] for row in opt.history]
        if any(
            row["detail"]["candidates"] != len(points) - j
            or feasible.get(i) != (row["objective"] if row["feasible"] else None)
            for j, (i, row) in enumerate(zip(ids, opt.history))
        ):
            raise ValueError(f"Candidate enumeration/objective mismatch: {task}/{seed}/{mode}")
        weights = [
            row.get("detail", {}).get("structures", {}).get("terminal", {})
            for row in opt.history[initial:]
        ]
        runs[mode] = dict(
            ids=ids,
            **_score(ids, feasible, optimum, budget),
            selection_s=float(sum(row["selection_s"] for row in opt.history)),
            terminal_weights=weights,
        )
    _validate_runs(runs, len(points), feasible, optimum, budget, initial)
    return dict(
        task=task, seed=int(seed), optimum=optimum, grid_size=len(points),
        feasible_grid=len(feasible), budget=budget, initial=initial, draws=draws,
        revision=REVISION, runs=runs,
    )


def block(job, budget=BUDGET, draws=DRAWS):
    root, task, seed = job
    path = Path(root) / task / f"{seed}.json"
    expected = dict(
        task=task, seed=int(seed), optimum=float(min(data(task)[5].values())),
        grid_size=len(data(task)[1]), feasible_grid=len(data(task)[5]),
        budget=budget, initial=min(INITIAL, budget), draws=draws, revision=REVISION,
    )
    if path.exists():
        row = read(path)
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Incompatible checkpoint: {path}")
        _validate_runs(row["runs"], expected["grid_size"], data(task)[5],
                       expected["optimum"], budget, expected["initial"])
        return dict(task=task, seed=seed, resumed=True)
    row = replay_block(task, seed, budget=budget, draws=draws)
    write(path, row)
    return dict(task=task, seed=seed, resumed=False)


def plan():
    files = [*sorted((ROOT / "aacbo").glob("*.py")),
             ROOT / "examples" / "otter.py",
             ROOT / "examples" / "trend_otter.py",
             ROOT / "examples" / "residual_otter.py",
             ROOT / "experiments" / "mechanism_v013.py",
             ROOT / "experiments" / "analyze_mechanism_v013.py",
             ROOT / "experiments" / "pilot_v010.py",
             ROOT / "experiments" / "launch_v010.py",
             Path(__file__)]
    return dict(
        protocol="v0.13 pre-registered physical mechanism heterogeneity",
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
        tasks=list(TASKS), definitions=TASK_DEFINITIONS,
        modes=list(MODES), structures={k: list(v) for k, v in STRUCTURES.items()},
        seeds=list(SEEDS), grid=grid(), packs={k: list(v) for k, v in PACKS.items()},
        speed=list(SPEED), climb=list(CLIMB),
        budget=BUDGET, initial=INITIAL, draws=DRAWS,
        residual_fraction=RESIDUAL_FRACTION,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files},
    )


def _manifest(config):
    payload = dict(config=config, experiment=dict(
        revision=REVISION, tasks=list(TASKS), modes=list(MODES),
        budget=BUDGET, initial=INITIAL, draws=DRAWS,
        blocks=len(TASKS) * len(SEEDS),
        trajectories=len(TASKS) * len(SEEDS) * len(MODES),
    ))
    return json.loads(json.dumps(payload, allow_nan=False))


def _worker_init():
    # Windows workers inherit the workstation's two-core mask; CI smoke tests
    # use one numerical thread without importing platform-specific APIs.
    if os.name == "nt":
        from experiments.pilot_v010 import limit
        limit()
    else:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)


def summarize(root, tasks=TASKS, seeds=SEEDS):
    root = Path(root)
    records = {
        task: {seed: read(root / task / f"{seed}.json") for seed in seeds}
        for task in tasks
    }
    arrays = {
        mode: np.array([
            [records[task][seed]["runs"][mode]["within005"] for seed in seeds]
            for task in tasks
        ], dtype=float)
        for mode in MODES
    }
    rng = np.random.default_rng(4130)
    bootstrap = rng.integers(len(seeds), size=(10000, len(seeds)))

    def paired(mode, baseline):
        delta = arrays[mode] - arrays[baseline]
        by_seed = delta.mean(axis=0)
        ci = np.percentile(by_seed[bootstrap].mean(axis=1), [2.5, 97.5])
        return dict(
            mean=float(delta.mean()),
            ci95=[float(ci[0]), float(ci[1])],
            slower=float(np.mean(delta > 0)),
            faster=float(np.mean(delta < 0)),
            tied=float(np.mean(delta == 0)),
        )

    summary = dict(
        n_tasks=len(tasks), n_seeds=len(seeds),
        n_blocks=len(tasks) * len(seeds),
        n_trajectories=len(tasks) * len(seeds) * len(MODES),
        primary="first evaluation within 0.5% of the feasible grid optimum",
        methods={},
    )
    for mode in MODES:
        rows = [records[t][s]["runs"][mode] for t in tasks for s in seeds]
        regrets = [r["final_regret"] for r in rows]
        summary["methods"][mode] = dict(
            first005=float(arrays[mode].mean()),
            hit6=int(np.sum(arrays[mode] <= 6)),
            hit12=int(np.sum(arrays[mode] <= BUDGET)),
            first_feasible_mean=float(np.mean([r["first_feasible"] for r in rows])),
            first_feasible_hits=int(sum(r["first_feasible"] <= BUDGET for r in rows)),
            first_feasible6=int(sum(r["first_feasible"] <= 6 for r in rows)),
            exact_hits=int(sum(r["exact"] <= BUDGET for r in rows)),
            exact_mean=float(np.mean([r["exact"] for r in rows])),
            mean_final_regret=(float(np.mean([x for x in regrets if x is not None]))
                               if any(x is not None for x in regrets) else None),
            no_feasible=int(sum(r["final_best"] is None for r in rows)),
            mean_feasible_evaluations=float(np.mean([r["feasible_count"] for r in rows])),
            mean_selection_s=float(np.mean([r["selection_s"] for r in rows])),
            per_task={
                task: dict(
                    first005=float(np.mean([
                        records[task][seed]["runs"][mode]["within005"] for seed in seeds
                    ])),
                    first_feasible=float(np.mean([
                        records[task][seed]["runs"][mode]["first_feasible"] for seed in seeds
                    ])),
                    hit6=int(sum(records[task][seed]["runs"][mode]["within005"] <= 6
                                 for seed in seeds)),
                    hit12=int(sum(records[task][seed]["runs"][mode]["within005"] <= BUDGET
                                  for seed in seeds)),
                    exact_hits=int(sum(records[task][seed]["runs"][mode]["exact"] <= BUDGET
                                       for seed in seeds)),
                    mean_final_regret=(
                        float(np.mean([records[task][seed]["runs"][mode]["final_regret"]
                                       for seed in seeds
                                       if records[task][seed]["runs"][mode]["final_regret"] is not None]))
                        if any(records[task][seed]["runs"][mode]["final_regret"] is not None
                               for seed in seeds) else None
                    ),
                )
                for task in tasks
            },
        )
        if mode != "shared_cv":
            summary["methods"][mode]["delta_vs_shared"] = paired(mode, "shared_cv")
        if mode != "private_cv":
            summary["methods"][mode]["delta_vs_private"] = paired(mode, "private_cv")
        slower = [
            [task, seed] for task in tasks for seed in seeds
            if records[task][seed]["runs"][mode]["within005"]
            > records[task][seed]["runs"]["private_cv"]["within005"]
        ]
        worse_regret = [
            [task, seed] for task in tasks for seed in seeds
            if records[task][seed]["runs"][mode]["final_regret"] is not None
            and records[task][seed]["runs"]["private_cv"]["final_regret"] is not None
            and records[task][seed]["runs"][mode]["final_regret"]
            > records[task][seed]["runs"]["private_cv"]["final_regret"] + 1e-9
        ]
        summary["methods"][mode]["slower_than_private"] = slower
        summary["methods"][mode]["slower_than_private_rate"] = len(slower) / (len(tasks) * len(seeds))
        summary["methods"][mode]["worse_final_regret_than_private"] = worse_regret
    return summary


def execute(root, config, tasks, seeds, check=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(config)
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError("Manifest changed; do not mix v0.13 results.")
    if not manifest_path.exists():
        if any(root.glob("*/*.json")):
            raise ValueError("Checkpoints exist without a manifest.")
        write(manifest_path, manifest)

    selected = (
        [(tasks[0], seeds[0]), (tasks[-1], seeds[1])]
        if check else [(task, seed) for task in tasks for seed in seeds]
    )
    jobs = [(root, task, seed) for task, seed in selected]
    with ProcessPoolExecutor(max_workers=2, initializer=_worker_init) as pool:
        first = []
        for count, result in enumerate(pool.map(block, jobs), 1):
            first.append(result)
            if not check and (count % 8 == 0 or count == len(jobs)):
                print(f"v0.13: {count}/{len(jobs)} paired blocks", flush=True)
        if check:
            before = {
                root / task / f"{seed}.json":
                (root / task / f"{seed}.json").stat().st_mtime_ns
                for task, seed in selected
            }
            second = list(pool.map(block, jobs))
            same_jobs = [(r["task"], r["seed"]) for r in first] == [
                (r["task"], r["seed"]) for r in second
            ]
            if (not same_jobs or any(r["resumed"] for r in first)
                    or not all(r["resumed"] for r in second) or any(
                        path.stat().st_mtime_ns != stamp for path, stamp in before.items()
                    )):
                raise RuntimeError("Checkpoint resume check failed")
            print("CHECK PASSED: paired initial designs, all methods, deterministic resume.")
            return None
    result = summarize(root, tasks, seeds)
    write(root / "summary.json", result)
    print(f"DONE: {result['n_blocks']} paired blocks, "
          f"{result['n_trajectories']} trajectories.")
    for mode, item in result["methods"].items():
        print(mode, round(item["first005"], 3),
              "delta(shared)=", item.get("delta_vs_shared", {}).get("mean"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "all"), nargs="?", default="check")
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()

    # Windows-only resource binding is intentionally delayed until after --help.
    from experiments.launch_v010 import bind
    import msvcrt

    bind("v0.13 mechanism heterogeneity")
    lock_path = ROOT / "results" / ".v013-mechanism.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Another AACBO experiment is running. Do not launch twice.")
        config = plan()
        if args.stage == "check":
            with TemporaryDirectory() as tmp:
                execute(Path(tmp) / "mechanisms", config,
                        ("shared_control", "local_efficiency"), (SEEDS[0], SEEDS[1]), True)
        else:
            execute(Path(args.output), config, TASKS, SEEDS, False)


if __name__ == "__main__":
    main()
