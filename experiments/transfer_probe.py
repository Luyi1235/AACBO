"""Offline, conditional cross-layout probe. No simulator or optimizer calls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits


def load(path):
    counts, designs, calls, features = {}, set(), set(), {}
    elapsed, residuals = [], []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            if row["event"] != "settled":
                continue
            if row["task_id"] in calls or not row["charged"]:
                raise ValueError("Unexpected settlement")
            calls.add(row["task_id"])
            design = row["candidate_id"]
            designs.add(design)
            layout = row["candidate"]["discrete"]["prop_layout"]
            feedback = row["feedback"]
            counts.setdefault(layout, Counter())[feedback["outcome"]] += 1
            elapsed.append(row["elapsed_seconds"])
            if feedback["objective_kind"] != "exact":
                if feedback["objective_Wh"] is not None:
                    raise ValueError("Unexpected inexact objective")
                continue
            m = row["worker_result"]["metrics"]
            if not feedback["completion"] or abs(feedback["objective_Wh"] - m["mission_depletion_Wh"]) > 1e-5:
                raise ValueError("Inconsistent mission objective")
            residuals.append(abs(m["mission_depletion_Wh"] - m["terminal_energy_Wh"]
                                 - m["battery_loss_energy_Wh"]))
            cruise, = [s for s in m["mission_slipstream"]["segments"] if s["segment"] == "cruise"]
            # Span fraction under the projected disks, clipped at the wingtips.
            # These completed designs have passed the non-overlap screen.
            plan = m["propulsion_geometry"]["layout_plan"]
            half, radius = plan["span_m"]/2, plan["diameter_m"]/2
            positions = sorted(plan["y_positions_m"])
            if any(b-a < 2*radius for a, b in zip(positions, positions[1:])):
                raise ValueError("Overlapping disks require interval union")
            coverage = sum(max(0, min(half, y+radius) - max(-half, y-radius))
                           for y in positions) / (2*half)
            # Keep the first completed observation per design across all arms and seeds.
            features.setdefault(design, (layout, row["seed"], [
                [m["terminal_energy_Wh"], m["maximum_terminal_power_W"], m["battery_loss_energy_Wh"], 0.],
                [cruise["axial_wake_mps"]["mean"], cruise["alpha_deg"]["mean"],
                 cruise["native_lift_increment"]["mean"], coverage]]))
    summary = dict(sha256=digest.hexdigest(), calls=len(calls), unique_candidates=len(designs),
                   outcomes=counts, median_call_seconds=median(elapsed), worker_hours=sum(elapsed)/3600,
                   max_abs_energy_residual_Wh=max(residuals), exact_calls=len(residuals),
                   unique_exact=len(features))
    layouts, seeds, data = map(np.asarray, zip(*features.values()))
    if not np.isfinite(data).all() or len(set(layouts)) != 2:
        raise ValueError("Expected finite data from two layouts")
    summary["span_coverage"] = {}
    for layout in sorted(set(layouts)):
        c = data[layouts == layout, 1, 3]
        summary["span_coverage"][layout] = dict(n=len(c), minimum=float(c.min()), maximum=float(c.max()))
    return summary, layouts, seeds, data


def predict(train, test, groups, rho):
    # A unit-variance Matern-5/2 GP with cross-layout correlation rho.
    # All GP variants use the same scales and prior mean from target support.
    def kernel(a, b):
        r = np.sqrt(5) * cdist(a, b)
        return (1 + r + r**2/3) * np.exp(-r)

    support = train[groups]
    scale = np.maximum(support[:, :-1].std(axis=0), 1e-10)
    x, z = train[:, :-1]/scale, test[:, :-1]/scale
    mu = support[:, -1].mean()
    k = kernel(x, x) * np.where(groups[:, None] == groups, 1., rho)
    cross = kernel(z, x) * np.where(groups, 1., rho)
    return mu + cross @ cho_solve(cho_factor(k + .01*np.eye(len(k))), train[:, -1]-mu)


def probe(layouts, seeds, data):
    results = {}
    for layout in sorted(set(layouts)):
        for name, values in [("loss_Wh", data[:, 0, :3]), ("cruise_delta_CL", data[:, 1, :3]),
                             ("cruise_delta_CL_with_coverage", data[:, 1, [0, 1, 3, 2]])]:
            scores = []
            for seed in sorted(set(seeds)):
                held = seeds == seed
                target = layouts == layout
                test = values[held & target]
                pool = values[~held & target]
                source = values[~held & ~target]
                rng = np.random.default_rng(seed)
                errors = {k: [] for k in ["independent", "partial", "pooled", "linear_target", "linear_pooled"]}
                for _ in range(20):
                    support = pool[rng.choice(len(pool), size=8, replace=False)]
                    train = np.vstack([support, source])
                    groups = np.arange(len(train)) < len(support)
                    for key, rho in [("independent", 0.), ("partial", .5), ("pooled", 1.)]:
                        pred = predict(train, test, groups, rho)
                        errors[key].append(np.mean(abs(pred - test[:, -1])))
                    for key, sample in [("linear_target", support), ("linear_pooled", train)]:
                        model = np.linalg.lstsq(np.c_[np.ones(len(sample)), sample[:, :-1]],
                                               sample[:, -1], rcond=None)[0]
                        pred = model[0] + test[:, :-1] @ model[1:]
                        errors[key].append(np.mean(abs(pred - test[:, -1])))
                scores.append(dict(seed=int(seed), n_test=len(test), n_source=len(source),
                                   mae={k: float(np.mean(v)) for k, v in errors.items()}))
            avg = {k: float(np.mean([s["mae"][k] for s in scores])) for k in errors}
            results[f"{layout}/{name}"] = dict(mean_fold_mae=avg, folds=scores)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summary, layouts, seeds, data = load(args.log)
    with threadpool_limits(1):
        results = probe(layouts, seeds, data)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(audit=summary, probe=results), indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    print(summary)
    for name, item in results.items():
        print(name, item["mean_fold_mae"])
