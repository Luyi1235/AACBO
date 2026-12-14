"""Sequential, single-point acquisition over alternative-specific subspaces."""
from math import prod

import numpy as np
from scipy.spatial.distance import cdist


def usability(space, points, history):
    z = np.array([space.encode(x) for x in points])
    if history:
        train = np.array([space.encode(r["design"]) for r in history])
        d2 = cdist(z, train, "sqeuclidean")
        weights = np.exp(-d2/(2*.35**2))
        # Local beta smoothing for the probability of a usable evaluation.
        valid = np.array([r["status"] == "complete" for r in history])
        success = (1 + weights @ valid)/(2 + weights.sum(axis=1))
        distance = np.sqrt(d2.min(axis=1))
    else:
        success, distance = np.full(len(z), .5), np.ones(len(z))
    return success, distance


def acquisition(graph, posterior, points, history, incumbent):
    if len(points) > 64:
        return np.vstack([acquisition(graph, posterior, points[i:i+64], history, incumbent)
                          for i in range(0, len(points), 64)])
    space = graph.space
    success, distance = usability(space, points, history)
    primary, secondary = np.zeros(len(points)), np.zeros(len(points))
    for branch in space.branches:
        idx = [i for i, p in enumerate(points) if p["branch"] == branch]
        if not idx:
            continue
        draws = posterior.sample([points[i] for i in idx])
        obj = draws[graph.objective]
        violation = np.zeros_like(obj, dtype=float)
        for name, scale in graph.constraints.items():
            violation += np.maximum(draws[name]/scale, 0)
        feasible = violation <= 0
        if incumbent is None:
            primary[idx] = feasible.mean(axis=1)
            secondary[idx] = 1/(1 + violation.mean(axis=1))
        else:
            primary[idx] = (np.maximum(incumbent-obj, 0)*feasible).mean(axis=1)
            secondary[idx] = (obj.std(axis=1)+1e-9)/(1 + violation.mean(axis=1))
    return np.column_stack((success*primary, success*secondary, distance))


def select(graph, history, incumbent, cfg):
    space = graph.space
    step = len(history)
    rng = np.random.default_rng([cfg.seed, step])
    seen = {space.key(r["design"]) for r in history}
    best = next((r["design"] for r in history if r["feasible"] and r["objective"] == incumbent), None)
    counts = {b: sum(r["design"]["branch"] == b for r in history) for b in space.branches}
    refine = cfg.refine if step >= cfg.initial else 0
    cap = cfg.candidates if not refine else max(1, (2*cfg.candidates+2)//3)
    points = space.pool(rng, cfg.pool, seen, limit=cfg.strata_limit, incumbent=best if step >= cfg.initial else None,
                        cap=cap, visits=counts)
    if not points:
        if any(prod(map(len, levels.values())) > cfg.strata_limit for levels in space.levels.values()):
            raise RuntimeError("No unseen candidate sampled; increase strata_limit or pool")
        if any(hasattr(d, "low") for dims in space.branches.values() for d in dims.values()):
            raise RuntimeError("No legal candidate sampled; check domain or increase pool")
        raise StopIteration("Discrete domain exhausted")
    if step < cfg.initial:
        evaluated = len(points)
        fewest = min(counts[p["branch"]] for p in points)
        points = [p for p in points if counts[p["branch"]] == fewest]
        if history:
            d = cdist([space.encode(x) for x in points], [space.encode(r["design"]) for r in history])
            distances = d.min(axis=1)
            points = [p for p, v in zip(points, distances) if v == distances.max()]
        return points[int(rng.integers(len(points)))], {"phase": "initial", "candidates": evaluated}

    posterior = graph.fit(history, cfg.draws, int(rng.integers(2**31)))
    scores = acquisition(graph, posterior, points, history, incumbent)
    for i in range(cfg.refine + 1):
        order = np.lexsort(scores.T[::-1])[::-1]
        if i == cfg.refine or len(points) >= cfg.candidates:
            break
        centers = []
        visited = set()
        for j in order:
            p = points[j]
            if p["branch"] not in visited:
                visited.add(p["branch"])
                centers.append(p)
        cap = max(1, (cfg.candidates-len(points))//(cfg.refine-i))
        extra = space.pool(rng, cfg.pool, seen | {space.key(p) for p in points},
                           centers, radius=.2*.3**i, cap=cap)
        if not extra:
            break
        scores = np.vstack((scores, acquisition(graph, posterior, extra, history, incumbent)))
        points.extend(extra)
    audit = {k: m.audit for k, m in posterior.models.items() if m.audit}
    extra_detail = {"sharing": audit} if audit else {}
    structures = {k: m.structure for k, m in posterior.models.items() if m.structure}
    if structures:
        extra_detail["structures"] = structures
    j = int(order[0])
    if cfg.fantasies and step+1 < cfg.budget and len(points) > 1:
        from .planning import plan
        j, extra_detail["plan"] = plan(graph, posterior, history, incumbent, points, scores,
                                       order, cfg, audit, value_mode=cfg.value_mode)
    local = posterior.local_weights(points[j])
    if local:
        extra_detail["local_weights"] = local
    return points[j], dict(phase="feasibility" if incumbent is None else "improvement",
                           **extra_detail,
                           score=float(scores[j, 0]), candidates=len(points),
                           rho={name: m.rho for name, m in posterior.models.items()},
                           weights={name: m.weights.tolist() for name, m in posterior.models.items()
                                    if len(m.components) > 1})
