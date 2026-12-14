"""Paired v0.12 replay of the two-hypothesis model on cached aircraft routes.

This script reuses only the existing development archive. It does not call RCAIDE
or read the reserved 320-design holdout.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from aacbo import Config, Graph, Optimizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "validation_v012" / "routes"
MODES = ("shared_cv", "private_cv", "guard_cv", "trend_pair", "binary")
STRUCTURES = dict(shared_cv=("shared",), private_cv=("private",),
                  guard_cv=("shared", "offset", "residual", "private"),
                  trend_pair=("shared", "residual"), binary=("shared", "private"))
BUDGET, INITIAL, DRAWS = 12, 4, 128
REVISION = "validation-v012-route-trend-pair"


def _context():
    # Imported lazily so --help and source compilation also work on non-Windows CI.
    from experiments.validate_v011 import ROUTES, SEEDS, data, graph_for, limit, plan, read, write
    return ROUTES, SEEDS, data, graph_for, limit, plan, read, write


def _graph(label, mode, fraction, graph_for):
    if mode in ("shared_cv", "private_cv", "guard_cv"):
        return graph_for(label, mode, fraction)

    base = graph_for(label, "guard_cv", fraction)
    spec = base.specs["terminal"]
    family = spec.effects
    selected = STRUCTURES[mode]
    lookup = dict(zip(family.names, family.options))
    family = replace(family, names=selected, options=tuple(lookup[k] for k in selected),
                     prior=(0.5, 0.5))
    terminal = replace(spec, effects=family)
    return Graph(base.space,
                 {b: [terminal if n.name == "terminal" else n for n in path]
                  for b, path in base.paths.items()},
                 base.objective, base.constraints)


def _score(ids, valid, optimum):
    values = [valid.get(i) for i in ids]
    best = min((v for v in values if v is not None), default=None)

    def hit(ratio):
        return next((j for j, v in enumerate(values, 1)
                     if v is not None and v <= optimum * ratio + 1e-9), BUDGET + 1)

    return dict(within005=hit(1.005), exact=hit(1.0),
                final_best=None if best is None else float(best),
                final_regret=None if best is None else float(best - optimum),
                feasible_count=sum(v is not None for v in values))


def _validate_runs(runs, size, valid, optimum):
    if set(runs) != set(MODES):
        raise ValueError("Missing or unexpected methods")
    starts = []
    for mode in MODES:
        run = runs[mode]
        ids = run["ids"]
        if (len(ids) != BUDGET
                or any(type(i) is not int or not 0 <= i < size for i in ids)
                or len(set(ids)) != BUDGET):
            raise ValueError(f"Invalid trajectory ({mode})")
        starts.append(ids[:INITIAL])
        if any(run.get(k) != v for k, v in _score(ids, valid, optimum).items()):
            raise ValueError(f"Corrupt score ({mode})")
        weights = run["terminal_weights"]
        if len(weights) != BUDGET - INITIAL:
            raise ValueError(f"Incomplete weight history ({mode})")
        for step in weights:
            if set(step) != set(STRUCTURES[mode]):
                raise ValueError(f"Unexpected terminal hypotheses ({mode})")
            probabilities = [details["weight"] for details in step.values()]
            if (not all(0 <= p <= 1 for p in probabilities)
                    or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-12)):
                raise ValueError(f"Invalid posterior weights ({mode})")
        if not math.isfinite(run["selection_s"]) or run["selection_s"] < 0:
            raise ValueError(f"Invalid selection time ({mode})")
    if any(start != starts[0] for start in starts[1:]):
        raise ValueError("Initial points are not paired")


def block(job):
    folder, label, seed, fraction = job
    ROUTES, SEEDS, data, graph_for, _, _, read, write = _context()
    graph0, points, bank, lookup, _, valid = data(label)
    if not valid:
        raise ValueError(f"No feasible cached designs for route {label}")
    optimum = float(min(valid.values()))
    metadata = dict(label=int(label), seed=int(seed), fraction=float(fraction),
                    optimum=optimum, grid_size=len(points), methods=list(MODES),
                    budget=BUDGET, initial=INITIAL, draws=DRAWS, revision=REVISION)
    path = folder / str(label) / f"{seed}.json"

    if path.exists():
        row = read(path)
        if {k: row.get(k) for k in metadata} != metadata:
            raise ValueError(f"Incompatible checkpoint: {path}")
        _validate_runs(row["runs"], len(points), valid, optimum)
        return dict(label=label, seed=seed)

    runs = {}
    cfg = Config(seed=int(seed), initial=INITIAL, budget=BUDGET, draws=DRAWS,
                 refine=0, strata_limit=84)
    for mode in MODES:
        graph = _graph(label, mode, fraction, graph_for)
        opt = Optimizer(graph, cfg, revision=REVISION)
        opt.run(lambda p, i: bank[lookup[graph0.space.key(p)]])
        ids = [lookup[graph0.space.key(r["design"])] for r in opt.history]
        if any(r["detail"]["candidates"] != len(points) - j
               or valid.get(i) != (r["objective"] if r["feasible"] else None)
               for j, (i, r) in enumerate(zip(ids, opt.history))):
            raise ValueError(f"Candidate enumeration or objective mismatch: {label}/{seed}/{mode}")
        scores = _score(ids, valid, optimum)
        weights = [r.get("detail", {}).get("structures", {}).get("terminal", {})
                   for r in opt.history[INITIAL:]]
        runs[mode] = dict(ids=ids, **scores,
                          selection_s=float(sum(r["selection_s"] for r in opt.history)),
                          terminal_weights=weights)

    _validate_runs(runs, len(points), valid, optimum)
    row = dict(**metadata, runs=runs)
    write(path, row)
    return dict(label=label, seed=seed)


def _worker_init():
    _, _, _, _, limit, _, _, _ = _context()
    limit()


def _manifest(config):
    payload = dict(protocol="v0.12 route replay", source=config,
                   experiment=dict(methods=list(MODES), budget=BUDGET, initial=INITIAL,
                                   draws=DRAWS, revision=REVISION,
                                   output=str(OUT.relative_to(ROOT))))
    payload["experiment"]["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Use the JSON representation on both sides of a restart comparison.
    return json.loads(json.dumps(payload, allow_nan=False))


def _summarize(root, routes, seeds, read, write):
    records = {int(label): {int(seed): read(root / str(label) / f"{seed}.json")
                            for seed in seeds} for label in routes}
    arrays = {
        mode: np.array([[records[int(k)][int(s)]["runs"][mode]["within005"]
                         for s in seeds] for k in routes], dtype=float)
        for mode in MODES
    }
    rng = np.random.default_rng(4110)
    draws = rng.integers(len(seeds), size=(10000, len(seeds)))

    def paired(mode, baseline):
        delta = arrays[mode] - arrays[baseline]
        by_seed = delta.mean(axis=0)
        ci = np.percentile(by_seed[draws].mean(axis=1), [2.5, 97.5])
        return dict(mean=float(delta.mean()), ci95=[float(ci[0]), float(ci[1])],
                    slower=float(np.mean(delta > 0)), faster=float(np.mean(delta < 0)))

    summary = dict(n_routes=len(routes), n_seeds=len(seeds), n_blocks=len(routes)*len(seeds),
                   n_trajectories=len(routes)*len(seeds)*len(MODES), methods={})
    for mode in MODES:
        final_regret = [records[int(k)][int(s)]["runs"][mode]["final_regret"]
                        for k in routes for s in seeds]
        exact = [records[int(k)][int(s)]["runs"][mode]["exact"]
                 for k in routes for s in seeds]
        summary["methods"][mode] = dict(
            within005=float(arrays[mode].mean()),
            hit6=float(np.mean(arrays[mode] <= 6)),
            hit12=float(np.mean(arrays[mode] <= 12)),
            exact=float(np.mean(exact)),
            final_regret=None if any(v is None for v in final_regret)
                         else float(np.mean(final_regret)),
            per_route={str(k): float(arrays[mode][i].mean()) for i, k in enumerate(routes)},
        )
        if mode != "shared_cv":
            summary["methods"][mode]["delta_vs_shared"] = paired(mode, "shared_cv")
        if mode != "private_cv":
            summary["methods"][mode]["delta_vs_private"] = paired(mode, "private_cv")
    write(root / "summary.json", summary)
    return summary


def execute(root, config, routes, seeds, check, read, write):
    root.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(config)
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError("Manifest changed; do not mix v0.12 results.")
    if not manifest_path.exists():
        if any(root.glob("*/*.json")):
            raise ValueError("Checkpoints exist without a manifest.")
        write(manifest_path, manifest)

    selected = ([(routes[0], seeds[0]), (routes[-1], seeds[1])]
                if check else [(k, s) for k in routes for s in seeds])
    folds = config["folds"]
    jobs = [(root, int(k), int(s), float(folds[str(k)]["fraction"])) for k, s in selected]
    with ProcessPoolExecutor(max_workers=2, initializer=_worker_init) as pool:
        first = []
        for count, result in enumerate(pool.map(block, jobs), 1):
            first.append(result)
            if not check and (count % 8 == 0 or count == len(jobs)):
                print(f"v0.12: {count}/{len(jobs)} paired blocks", flush=True)
        if check:
            before = {root / str(k) / f"{s}.json": (root / str(k) / f"{s}.json").stat().st_mtime_ns
                      for k, s in selected}
            second = list(pool.map(block, jobs))
            if first != second or any(p.stat().st_mtime_ns != t for p, t in before.items()):
                raise RuntimeError("Checkpoint resume check failed")
            print("CHECK PASSED: route cache, paired initialization and resume.")
            return None

    summary = _summarize(root, routes, seeds, read, write)
    print("DONE: v0.12 route replay")
    for mode, result in summary["methods"].items():
        print(mode, round(result["within005"], 3),
              "delta(shared)=", result.get("delta_vs_shared"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("check", "all"), default="check")
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()

    # This experiment uses the existing Windows archive and the same two-core policy.
    from experiments.launch_v010 import bind
    bind("v0.12 route replay")
    import msvcrt

    ROUTES, SEEDS, _, _, _, plan, read, write = _context()
    config = plan()
    root = Path(args.output)
    lock_path = ROOT / "results" / ".v012-route.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Another AACBO experiment is running.")
        if args.stage == "check":
            with TemporaryDirectory() as tmp:
                execute(Path(tmp) / "routes", config, ROUTES, SEEDS, True, read, write)
        else:
            execute(root, config, ROUTES, SEEDS, False, read, write)


if __name__ == "__main__":
    main()
