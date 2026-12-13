"""A short-horizon decision rule for complete, constrained mechanism observations."""
import numpy as np
from scipy.spatial.distance import cdist

from .search import acquisition, usability


def bridge_scores(graph, posterior, history, points):
    """Nominate comparable, non-redundant inputs. These scores are not rewards."""
    obs = [graph.observed(r["design"], r["values"]) for r in history if r["status"] == "complete"]
    score = np.zeros(len(points))
    for b in graph.paths:
        idx = [i for i, p in enumerate(points) if p["branch"] == b]
        if not idx:
            continue
        nodes = [(n, pair) for n in graph.specs.values() if n.guard
                 for pair in n.guard.pairs if b in pair]
        if not nodes:
            continue
        for start in range(0, len(idx), 64):
            batch = idx[start:start+64]
            draws = posterior.sample([points[i] for i in batch])
            for n, pair in nodes:
                x = np.stack([draws[k] for k in n.parents], axis=-1)/n.scales
                def proximity(label):
                    seen = [[r[k] for k in n.parents] for r in obs if r["branch"] == label]
                    if not seen:
                        return np.zeros(x.shape[:2])
                    d = cdist(x.reshape(-1, len(n.parents)), np.asarray(seen)/n.scales).min(axis=1)
                    return np.exp(-.5*(d.reshape(x.shape[:2])/n.guard.radius)**2)
                other = pair[1] if b == pair[0] else pair[0]
                score[batch] += (proximity(other)*(1-proximity(b))).mean(axis=1)
    return score


def plan(graph, posterior, history, incumbent, points, scores, order, cfg, audit):
    bridge = bridge_scores(graph, posterior, history, points) if audit else np.zeros(len(points))
    ids = [int(order[0])]
    if bridge.max() > 0:
        ids.append(int(bridge.argmax()))
    represented = {points[i]["branch"] for i in ids}
    for i in order:
        if points[i]["branch"] not in represented:
            ids.append(int(i))
            represented.add(points[i]["branch"])
    ids = list(dict.fromkeys(ids + list(map(int, order))))[:cfg.shortlist]
    first = [points[i] for i in ids]
    p_ok, _ = usability(graph.space, first, history)
    # The same future actions and random numbers are used for every first action.
    # The queried candidate is excluded even if its solver fails.
    details = []
    for j, i in enumerate(ids):
        x = points[i]
        future = first[:j]+first[j+1:]
        values = posterior.sample([x])
        active = [k for k in graph.specs if k in values and graph.specs[k] in graph.paths[x["branch"]]]
        failed = history+[dict(design=x, status="failed")]
        if_failed = acquisition(graph, posterior, future, failed, incumbent)[:, 0].max()
        continuation = []
        changed = 0
        for s in range(cfg.fantasies):
            valid = all(values[k][0,s] <= 0 for k in graph.constraints)
            if valid and incumbent is None:
                continuation.append(0.)
                continue
            best = min(incumbent, float(values[graph.objective][0,s])) if valid else incumbent
            row = dict(design=x, status="complete", values={k: float(values[k][0,s]) for k in active})
            augmented = history+[row]
            next_post = graph.fit(augmented, cfg.draws, posterior.seed,
                                  frozen=audit if cfg.freeze_guard else None)
            changed += int(any([r["rho"] for r in next_post.models[k].audit] !=
                               [r["rho"] for r in prev] for k, prev in audit.items()))
            continuation.append(acquisition(graph, next_post, future, augmented, best)[:, 0].max())
        if incumbent is None:
            # Stratify by first-step feasibility so the two-step probability stays <= 1.
            misses = [v for s,v in enumerate(continuation)
                      if any(values[k][0,s] > 0 for k in graph.constraints)]
            later = (p_ok[j]-scores[i, 0])*(np.mean(misses) if misses else 0.)
        else:
            later = p_ok[j]*np.mean(continuation)
        later += (1-p_ok[j])*if_failed
        details.append(dict(design=x, bridge=float(bridge[i]), immediate=float(scores[i, 0]),
                            continuation=float(later), total=float(scores[i, 0]+later),
                            p_complete=float(p_ok[j]), changed_fantasies=changed))
    chosen = max(range(len(ids)), key=lambda j: (details[j]["total"], -j))
    return ids[chosen], dict(chosen=chosen, alternatives=details, freeze_guard=cfg.freeze_guard)
