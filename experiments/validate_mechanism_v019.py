"""Paired, resumable v0.19 decision-value experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy.special import softmax
from aacbo import Config, Optimizer
from experiments import mechanism_v019 as m
from experiments.validate_mechanism_v013 import ROOT, _score, _worker_init, read, write

OUT = ROOT / "results" / "validation_v019" / "decision_value"
BOOT = 10000


def config(seed, mode, *, budget=m.BUDGET, draws=m.DRAWS,
           fantasies=m.FANTASIES, shortlist=m.SHORTLIST):
    lookahead = not mode.endswith("_myopic")
    return Config(
        seed=int(seed), initial=m.INITIAL, budget=budget, draws=draws,
        refine=0, strata_limit=128, candidates=512,
        fantasies=fantasies if lookahead else 0, shortlist=shortlist,
        value_mode="mechanism_voi" if mode.endswith("_mechanism_voi") else "continuation",
    )


def replay(task, seed, mode, *, budget=m.BUDGET, draws=m.DRAWS,
           fantasies=m.FANTASIES, shortlist=m.SHORTLIST):
    base, points, bank, lookup, obs, valid = m.data(task)
    opt = Optimizer(m.graphs()[mode], config(seed, mode, budget=budget, draws=draws,
                                             fantasies=fantasies, shortlist=shortlist),
                    revision=m.REVISION)
    opt.run(lambda p, i: bank[lookup[base.space.key(p)]])
    ids = [lookup[base.space.key(row["design"])] for row in opt.history]
    for j, (i, row) in enumerate(zip(ids, opt.history)):
        if (row["detail"]["candidates"] != len(points) - j
                or row["objective"] != obs[i][base.objective]
                or row["feasible"] != (i in valid)):
            raise ValueError((task, seed, mode, j, "candidate/response mismatch"))

    trace = []
    for row in opt.history[m.INITIAL:]:
        plan = row["detail"].get("plan")
        if plan is None:
            continue
        fields = ("immediate", "baseline", "continuation_updated",
                  "continuation_frozen", "data_value", "mechanism_value",
                  "total_value", "failure_continuation", "p_complete", "score")
        alternatives = [
            {key: float(alt[key]) for key in fields}
            for alt in plan["alternatives"]
        ]
        chosen = int(plan["chosen"])
        trace.append(dict(step=int(row["id"]), chosen=chosen,
                          selected=alternatives[chosen], alternatives=alternatives))
    return dict(
        ids=ids,
        **_score(ids, valid, min(valid.values()), budget),
        selection_s=float(sum(row["selection_s"] for row in opt.history)),
        terminal_weights=[
            row["detail"].get("structures", {}).get("terminal", {})
            for row in opt.history[m.INITIAL:]
        ],
        decision_trace=trace,
    )


def validate(row, task, seed, *, methods=m.MODES, budget=m.BUDGET,
             draws=m.DRAWS, initial=m.INITIAL):
    _, points, _, _, _, valid = m.data(task)
    optimum = min(valid.values())
    expected = dict(task=task, seed=seed, revision=m.REVISION,
                    budget=budget, draws=draws, grid_size=len(points),
                    feasible_grid=len(valid), optimum=optimum)
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint metadata mismatch")
    if set(row.get("runs", {})) != set(methods):
        raise ValueError("Checkpoint method set mismatch")
    starts = []
    for mode in methods:
        run = row["runs"][mode]
        ids = run["ids"]
        if (len(ids) != budget or len(set(ids)) != budget
                or any(type(i) is not int or not 0 <= i < len(points) for i in ids)):
            raise ValueError("Invalid trajectory: " + mode)
        starts.append(ids[:initial])
        for key, value in _score(ids, valid, optimum, budget).items():
            if run.get(key) != value:
                raise ValueError("Invalid score: " + mode + "/" + key)
        if not math.isfinite(run["selection_s"]) or run["selection_s"] < 0:
            raise ValueError("Invalid selection time: " + mode)
        weights = run["terminal_weights"]
        if len(weights) != budget - initial:
            raise ValueError("Incomplete mechanism-weight history: " + mode)
        family = m.graphs()[mode].specs["terminal"].effects
        prior = np.asarray(family.prior, dtype=float)
        power = m.MODE_POWER[mode]
        for step in weights:
            if set(step) != {"shared", "residual"}:
                raise ValueError("Unexpected hypothesis names: " + mode)
            items = [step["shared"], step["residual"]]
            probability = np.asarray([item["weight"] for item in items], dtype=float)
            evidence = np.asarray([item["log_evidence"] for item in items], dtype=float)
            if (not np.isfinite(probability).all() or np.min(probability) < 0
                    or np.max(probability) > 1 or not np.isfinite(evidence).all()
                    or not np.isclose(probability.sum(), 1., atol=1e-12)):
                raise ValueError("Invalid mechanism posterior: " + mode)
            expected_weights = softmax(np.log(prior) + power * evidence)
            if not np.allclose(probability, expected_weights, rtol=1e-11, atol=1e-12):
                raise ValueError("Mechanism evidence update mismatch: " + mode)

        trace = run.get("decision_trace", [])
        expected_trace = 0 if mode.endswith("_myopic") else max(0, budget - initial - 1)
        if len(trace) != expected_trace:
            raise ValueError("Incomplete decision-value trace: " + mode)
        for step in trace:
            selected = step["selected"]
            for alt in step["alternatives"]:
                if not all(math.isfinite(alt[key]) for key in (
                    "immediate", "baseline", "continuation_updated", "continuation_frozen",
                    "data_value", "mechanism_value", "total_value", "failure_continuation",
                    "p_complete", "score"
                )):
                    raise ValueError("Non-finite decision value: " + mode)
                if not math.isclose(alt["total_value"],
                                    alt["data_value"] + alt["mechanism_value"],
                                    rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("Decision-value decomposition mismatch: " + mode)
                if mode.endswith("_mechanism_voi") and not math.isclose(
                        alt["score"], alt["immediate"] + alt["mechanism_value"],
                        rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("Wrong mechanism-VOI action score: " + mode)
                if mode.endswith("_lookahead") and not math.isclose(
                        alt["score"],
                        alt["immediate"] + alt["p_complete"] * alt["continuation_updated"]
                        + (1-alt["p_complete"]) * alt["failure_continuation"],
                        rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("Wrong continuation action score: " + mode)
                if mode.startswith("tau0_") and abs(alt["mechanism_value"]) > 1e-12:
                    raise ValueError("Zero evidence power must have zero mechanism value")
        for step in trace:
            if step["chosen"] < 0 or step["chosen"] >= len(step["alternatives"]):
                raise ValueError("Invalid selected alternative: " + mode)
            if step["selected"] != step["alternatives"][step["chosen"]]:
                raise ValueError("Selected decision trace does not match its alternative: " + mode)
    if any(start != starts[0] for start in starts[1:]):
        raise ValueError("Methods do not share the same initial designs")
    return row


def block(job, *, modes=m.MODES, budget=m.BUDGET, draws=m.DRAWS,
          fantasies=m.FANTASIES, shortlist=m.SHORTLIST):
    root, task, seed = job
    path = Path(root) / task / f"{seed}.json"
    if path.exists():
        validate(read(path), task, seed, methods=modes, budget=budget, draws=draws)
        return task, seed
    _, points, _, _, _, valid = m.data(task)
    row = dict(task=task, seed=seed, revision=m.REVISION, budget=budget,
               draws=draws, grid_size=len(points), feasible_grid=len(valid),
               optimum=min(valid.values()), runs={
                   mode: replay(task, seed, mode, budget=budget, draws=draws,
                                fantasies=fantasies, shortlist=shortlist)
                   for mode in modes
               })
    validate(row, task, seed, methods=modes, budget=budget, draws=draws)
    write(path, row)
    return task, seed


def manifest():
    root = ROOT
    files = [*sorted((root / "aacbo").glob("*.py")),
             *[root / "examples" / name for name in
               ("otter.py", "trend_otter.py", "residual_otter.py")],
             *[root / "experiments" / name for name in
               ("mechanism_v019.py", "validate_mechanism_v019.py",
                "validate_mechanism_v013.py", "pilot_v010.py", "launch_v010.py")]]
    return json.loads(json.dumps(dict(
        revision=m.REVISION, python=sys.version, numpy=np.__version__,
        scipy=scipy.__version__, tasks=m.TASKS, definitions=m.DEFINITIONS,
        seeds=m.SEEDS, modes=m.MODES, evidence_power=m.MODE_POWER,
        value_mode=m.MODE_VALUE, grid=m.grid(), budget=m.BUDGET,
        initial=m.INITIAL, draws=m.DRAWS, fantasies=m.FANTASIES,
        shortlist=m.SHORTLIST, fraction=m.FRACTION, bootstrap=BOOT,
        hashes={p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files}
    ), allow_nan=False))


def summarize(root, tasks=m.TASKS, seeds=m.SEEDS, modes=m.MODES,
              budget=m.BUDGET, initial=m.INITIAL, draws=m.DRAWS):
    rows = {(task, seed): validate(read(Path(root) / task / f"{seed}.json"),
                                   task, seed, methods=modes, budget=budget,
                                   draws=draws, initial=initial)["runs"]
            for task in tasks for seed in seeds}
    boot = np.random.default_rng(4190).integers(len(seeds), size=(BOOT, len(seeds)))

    def arr(mode, key, selected_tasks):
        return np.asarray([[rows[task, seed][mode][key] for seed in seeds]
                           for task in selected_tasks], dtype=float)

    def stats(mode, selected_tasks):
        first = arr(mode, "within005", selected_tasks)
        exact = arr(mode, "exact", selected_tasks)
        regret = arr(mode, "final_regret", selected_tasks)
        feasible = arr(mode, "first_feasible", selected_tasks)
        return dict(
            first005=float(first.mean()),
            hits={str(n): int((first <= n).sum()) for n in (4, 6, 8, 12, 16) if n <= budget},
            exact_hits=int((exact <= budget).sum()),
            exact_first=float(exact.mean()),
            regret_conditional=float(regret[np.isfinite(regret)].mean())
                if np.isfinite(regret).any() else None,
            no_feasible=int((~np.isfinite(regret)).sum()),
            first_feasible=float(feasible.mean()),
            selection_s=float(arr(mode, "selection_s", selected_tasks).mean()),
        )

    def diff(left, right, key, selected_tasks):
        d = arr(left, key, selected_tasks) - arr(right, key, selected_tasks)
        if not np.isfinite(d).all():
            return None
        per_seed = d.mean(axis=0)
        ci = np.percentile(per_seed[boot].mean(axis=1), [2.5, 97.5])
        return dict(mean=float(d.mean()), ci95=ci.tolist(),
                    worse=float((d > 1e-9).mean()))

    groups = {
        "all": tuple(tasks),
        "shared": tuple(t for t in tasks if m.DEFINITIONS[t][1] == "both"),
        "heterogeneous": tuple(t for t in tasks if m.DEFINITIONS[t][1] != "both"),
    }
    groups = {name: values for name, values in groups.items() if values}
    comparisons = [
        ("tau1_myopic", "tau0_myopic"),
        ("tau0_lookahead", "tau0_myopic"),
        ("tau1_lookahead", "tau1_myopic"),
        ("tau0_mechanism_voi", "tau0_myopic"),
        ("tau1_mechanism_voi", "tau1_myopic"),
        ("tau1_mechanism_voi", "tau1_lookahead"),
        ("tau1_lookahead", "tau0_lookahead"),
        ("tau1_mechanism_voi", "tau0_mechanism_voi"),
    ]
    result = {}
    for label, selected_tasks in groups.items():
        result[label] = dict(
            blocks=len(selected_tasks) * len(seeds),
            methods={mode: stats(mode, selected_tasks) for mode in modes},
            comparisons={
                left + " - " + right: {
                    key: diff(left, right, key, selected_tasks)
                    for key in ("within005", "final_regret")
                }
                for left, right in comparisons if left in modes and right in modes
            },
        )

    calibration = {}
    decision_values = {}
    for label, selected_tasks in groups.items():
        truth = np.asarray([
            float(m.DEFINITIONS[task][1] != "both")
            for task in selected_tasks for seed in seeds
            for _ in range(budget - initial)
        ])
        calibration[label] = {}
        decision_values[label] = {}
        for mode in modes:
            weights = np.asarray([
                step["residual"]["weight"]
                for task in selected_tasks for seed in seeds
                for step in rows[task, seed][mode]["terminal_weights"]
            ], dtype=float)
            calibration[label][mode] = dict(
                brier=float(np.mean((weights - truth)**2)),
                log_loss=float(-np.mean(
                    truth*np.log(np.clip(weights, 1e-12, 1.))
                    + (1-truth)*np.log(np.clip(1-weights, 1e-12, 1.))
                )),
            )
            chosen = [step["selected"] for task in selected_tasks for seed in seeds
                      for step in rows[task, seed][mode]["decision_trace"]]
            if chosen:
                mv = np.asarray([x["mechanism_value"] for x in chosen])
                dv = np.asarray([x["data_value"] for x in chosen])
                tv = np.asarray([x["total_value"] for x in chosen])
                decision_values[label][mode] = dict(
                    mean_mechanism_value=float(mv.mean()),
                    median_mechanism_value=float(np.median(mv)),
                    positive_mechanism_value_fraction=float(np.mean(mv > 1e-12)),
                    negative_mechanism_value_fraction=float(np.mean(mv < -1e-12)),
                    mean_data_value=float(dv.mean()),
                    mean_total_value=float(tv.mean()),
                )
            else:
                decision_values[label][mode] = None

    task_results = {
        task: {mode: dict(first005=float(np.mean([rows[task, seed][mode]["within005"]
                                                  for seed in seeds])),
                          regret=float(np.mean([rows[task, seed][mode]["final_regret"]
                                                for seed in seeds])))
               for mode in modes}
        for task in tasks
    }
    return dict(
        blocks=len(rows), trajectories=len(rows) * len(modes),
        groups=result, calibration=calibration,
        decision_values=decision_values, task_results=task_results,
        limits=("Fixed analytical stress tasks; seed bootstrap only; no multiple-comparison "
                "correction. Decision values are one-step, shortlist-local acquisition units."),
    )


def execute(root, check=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "run.log"
    log_path.write_text("", encoding="utf-8")
    started = __import__("time").perf_counter()

    def log(message):
        line = str(message)
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    exit_code = 0
    try:
        log("START=" + __import__("datetime").datetime.now().astimezone().isoformat())
        log("REVISION=" + m.REVISION)
        log("PYTHON=" + sys.version.replace("\n", " "))
        log("NUMPY=" + np.__version__)
        log("SCIPY=" + scipy.__version__)
        log("CPU_LOGICAL=" + str(os.cpu_count()))
        log("TASKS=" + ",".join(m.TASKS))
        log("SEEDS=" + str(m.SEEDS[0]) + "-" + str(m.SEEDS[-1]))
        log("METHODS=" + ",".join(m.MODES))
        log("FANTASIES=" + str(m.FANTASIES) + " SHORTLIST=" + str(m.SHORTLIST))
        log("BUDGET=" + str(m.BUDGET) + " INITIAL=" + str(m.INITIAL)
            + " DRAWS=" + str(m.DRAWS))
        manifest_path = root / "manifest.json"
        expected = manifest()
        if manifest_path.exists():
            if read(manifest_path) != expected:
                raise ValueError("Manifest changed")
        else:
            if any(root.glob("*/*.json")):
                raise ValueError("Checkpoints without manifest")
            write(manifest_path, expected)
        pairs = ([(m.TASKS[0], m.SEEDS[0]), (m.TASKS[-1], m.SEEDS[1])] if check else
                 [(task, seed) for task in m.TASKS for seed in m.SEEDS])
        jobs = [(root, task, seed) for task, seed in pairs]
        with ProcessPoolExecutor(2, initializer=_worker_init) as pool:
            done = []
            for i, item in enumerate(pool.map(block, jobs), 1):
                done.append(item)
                if i % 8 == 0 or i == len(jobs):
                    log(f"v019 {i}/{len(jobs)} blocks")
            if check:
                stamps = {root/task/f"{seed}.json":
                          (root/task/f"{seed}.json").stat().st_mtime_ns
                          for task, seed in pairs}
                if list(pool.map(block, jobs)) != done or any(
                        path.stat().st_mtime_ns != stamp for path, stamp in stamps.items()):
                    raise ValueError("Resume changed checkpoints")
                log("CHECK PASSED")
                return
        expected_files = {root/task/f"{seed}.json" for task, seed in pairs}
        if set(root.glob("*/*.json")) != expected_files:
            raise ValueError("Unexpected checkpoint set")
        summary = summarize(root)
        write(root / "summary.json", summary)
        for mode, result in summary["groups"]["all"]["methods"].items():
            log(mode + " " + str(result["first005"]) + " "
                + str(result["exact_hits"]) + " " + str(result["regret_conditional"]))
        log("DONE " + str(summary["blocks"]) + " blocks "
            + str(summary["trajectories"]) + " trajectories")
    except Exception as exc:
        exit_code = 1
        log("ERROR=" + type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        log("END=" + __import__("datetime").datetime.now().astimezone().isoformat())
        log("ELAPSED_SECONDS=" + str(__import__("time").perf_counter() - started))
        log("EXIT_CODE=" + str(exit_code))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "all"), nargs="?", default="check")
    args = parser.parse_args()
    if os.name == "nt":
        from experiments.launch_v010 import bind
        import msvcrt
        bind("v0.19 decision-value experiment")
        lock = ROOT / "results" / ".v019-decision-value.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a+b") as handle:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise SystemExit("Another v0.19 run is active.")
            if args.stage == "check":
                with TemporaryDirectory() as tmp:
                    execute(Path(tmp) / "check", True)
            else:
                execute(OUT)
    elif args.stage == "check":
        with TemporaryDirectory() as tmp:
            execute(Path(tmp) / "check", True)
    else:
        raise SystemExit("Full v0.19 run is reserved for the workstation.")


if __name__ == "__main__":
    main()
