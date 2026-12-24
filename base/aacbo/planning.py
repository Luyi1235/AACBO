"""Short-horizon planning and decision value of mechanism evidence."""
import numpy as np
from scipy.spatial.distance import cdist

from .effects import EffectFamily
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


def plan(graph, posterior, history, incumbent, points, scores, order, cfg, audit,
         value_mode="continuation"):
    """Choose a first action by continuation value or mechanism-specific decision value.

    The mechanism value is the expected change in the best next-step acquisition caused
    by updating EffectFamily weights, relative to refitting the same component GPs while
    freezing their current mixture weights. It is a decision diagnostic, not information
    gain in nats and not a posterior probability.
    """
    if value_mode not in ("continuation", "mechanism_voi"):
        raise ValueError("Unknown planning value mode")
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
    frozen_weights = {
        name: model.weights.copy()
        for name, model in posterior.models.items()
        if (isinstance(model.spec.effects, EffectFamily)
            and model.spec.effects.evidence_power is not None)
    }

    details = []
    for j, i in enumerate(ids):
        x = points[i]
        future = first[:j] + first[j+1:]
        values = posterior.sample([x])
        active = [k for k in graph.specs
                  if k in values and graph.specs[k] in graph.paths[x["branch"]]]
        failed = history + [dict(design=x, status="failed")]
        if_failed = (float(acquisition(graph, posterior, future, failed, incumbent)[:, 0].max())
                     if future else 0.0)
        baseline = (float(acquisition(graph, posterior, future, history, incumbent)[:, 0].max())
                    if future else 0.0)
        continuation, frozen_continuation = [], []
        changed = 0
        for s in range(cfg.fantasies):
            feasible = all(values[k][0, s] <= 0 for k in graph.constraints)
            best = incumbent
            if feasible and (best is None or float(values[graph.objective][0, s]) < best):
                best = float(values[graph.objective][0, s])
            row = dict(design=x, status="complete",
                       values={k: float(values[k][0, s]) for k in active})
            augmented = history + [row]
            frozen_guard = audit if cfg.freeze_guard else None
            next_post = graph.fit(augmented, cfg.draws, posterior.seed, frozen=frozen_guard)
            changed += int(any(
                [r["rho"] for r in next_post.models[k].audit] != [r["rho"] for r in prev]
                for k, prev in audit.items()
            ))
            updated_value = (float(acquisition(graph, next_post, future, augmented, best)[:, 0].max())
                             if future else 0.0)
            continuation.append(updated_value)

            if not frozen_weights:
                fixed_value = updated_value
            else:
                updated_weights = {name: next_post.models[name].weights
                                   for name in frozen_weights}
                unchanged = all(np.allclose(updated_weights[name], frozen_weights[name],
                                            rtol=0., atol=1e-14)
                                for name in frozen_weights)
                if unchanged:
                    fixed_value = updated_value
                else:
                    fixed_post = graph.fit(augmented, cfg.draws, posterior.seed,
                                           frozen=frozen_guard, frozen_weights=frozen_weights)
                    fixed_value = (float(acquisition(graph, fixed_post, future,
                                                     augmented, best)[:, 0].max())
                                   if future else 0.0)
            frozen_continuation.append(fixed_value)

        updated_mean = float(np.mean(continuation))
        frozen_mean = float(np.mean(frozen_continuation))
        data_value = float(p_ok[j] * (frozen_mean - baseline))
        mechanism_value = float(p_ok[j] * (updated_mean - frozen_mean))
        total_value = data_value + mechanism_value
        immediate = float(scores[i, 0])
        if value_mode == "continuation":
            later = float(p_ok[j] * updated_mean + (1-p_ok[j]) * if_failed)
            score = immediate + later
        else:
            later = total_value
            score = immediate + mechanism_value
        details.append(dict(
            design=x, bridge=float(bridge[i]), immediate=immediate,
            continuation=updated_mean, continuation_updated=updated_mean,
            continuation_frozen=frozen_mean, baseline=baseline,
            data_value=data_value, mechanism_value=mechanism_value,
            total_value=total_value, failure_continuation=if_failed,
            continuation_bonus=later, p_complete=float(p_ok[j]),
            changed_fantasies=changed, score=float(score), total=float(score),
        ))
    chosen = max(range(len(ids)), key=lambda j: (details[j]["score"], -j))
    return ids[chosen], dict(chosen=chosen, alternatives=details,
                             freeze_guard=cfg.freeze_guard, value_mode=value_mode)
