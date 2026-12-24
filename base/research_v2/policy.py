"""C10-compatible one-step BO. All observations are local to one history."""
from dataclasses import replace
import math
import numpy as np

from aacbo import Graph, Config
from aacbo.search import select, usability
from experiment_c_20261218 import c4_problem as c

PRIMARY = ('S0', 'S1', 'M0', 'M1')
PORTS = ('S', 'M', 'R', 'I', 'K')


def amplitude(component, y):
    """MLE for a common multiplier on the entire training covariance, including nugget."""
    if len(y) == 0:
        return 1.
    center = y - component.spec.mean - component.F @ component.effects.mean
    q = float(center @ component.alpha / len(y))
    if not math.isfinite(q) or q < 0:
        raise ValueError('Invalid variance estimate')
    # No scale information for a perfectly zero residual vector.
    return math.sqrt(q) if q else 1.


class PolicyGraph(Graph):
    def __init__(self, base, paths, estimate):
        super().__init__(base.space, paths, base.objective, base.constraints)
        self.estimate = estimate
        self.last = None

    def fit(self, history, draws, seed, **kwargs):
        post = super().fit(history, draws, seed, **kwargs)
        if self.estimate:
            y = np.array([r['values']['terminal'] for r in history if r['status'] == 'complete'])
            for model in post.models['terminal'].components:
                model.spread = amplitude(model, y)
        self.last = post
        return post


def labels(row, direct):
    if row['status'] != 'complete':
        return {}
    j = row['objective']
    con = row['constraints']
    if direct:
        return dict(terminal=j, **con)
    return dict(terminal=j, airframe=row['airframe'], throttle=con['throttle'],
                soc_delta=con['reserve'] - (j / row['capacity'] - .35))


def graph_for(method, history):
    if method == 'MixedBO':
        base = c.graph('MixedBO', history)
        return PolicyGraph(base, base.paths, False)
    if method in ('ARD', 'Features', 'Network'):
        from .controls import control_graph
        return control_graph(method, history)
    if len(method) != 2 or method[0] not in PORTS or method[1] not in '01':
        raise ValueError(method)
    base = c.graph('AACBO', history)
    node = base.specs['terminal']
    family = node.effects
    if method[0] != 'M':
        common, independent = family.options
        effect = dict(S=common, R=independent,
                      K=replace(common, residual_share=.5),
                      I=replace(independent, share=(0.,) * len(common.share)))[method[0]]
        # One-option families preserve the C10 Sobol coordinates.
        node = replace(node, effects=replace(family, options=(effect,), names=(method[0],),
                                             prior=(1.,)))
    paths = {b: [node if n.name == 'terminal' else n for n in path]
             for b, path in base.paths.items()}
    return PolicyGraph(base, paths, method[1] == '1')


def prepare(method, rows):
    direct = method in ('MixedBO', 'Features', 'ARD')
    history = [dict(r, values=labels(r, direct)) for r in rows]
    graph = graph_for(method, history)
    best = min((r['objective'] for r in rows if r['feasible']), default=None)
    return graph, history, best


def forecast(post, x, rows, best):
    draws = post.sample([x])
    j = draws['terminal'][0]
    soc = .65 - draws['reserve'][0]
    ok = np.logical_and.reduce([draws[k][0] <= 0 for k in post.graph.constraints])
    p = float(usability(post.graph.space, [x], rows)[0][0])
    joint = None if best is None else float((ok & (j < best)).mean())
    ei = float(ok.mean() if best is None else (np.maximum(best-j, 0)*ok).mean())
    return dict(pred_J=float(j.mean()), sd_J=float(j.std()), pred_soc=float(soc.mean()),
                sd_soc=float(soc.std()), p_feasible=float(ok.mean()), p_joint=joint,
                incumbent=best, usability=p, utility=ei,
                amplitude=[float(getattr(m, 'spread', 1.)) for m in post.models['terminal'].components])


def propose(method, rows, seed):
    if len(rows) < c.INIT:
        raise ValueError('Complete shared initialization before proposing')
    if sum(r['status'] == 'complete' for r in rows) < 4:
        # Avoid arbitrary response priors after widespread numerical failures.
        from random import Random
        rng = Random(seed + len(rows))
        for _ in range(100):
            x = c.decode(rng.choice(list(c.LEVELS)), [rng.random() for _ in range(8)])
            x = c.wing_family(x, rng.random())
            if all(r['design'] != x for r in rows):
                return x, {'phase': 'recovery'}
        raise RuntimeError('No unseen design')
    graph, history, best = prepare(method, rows)
    cfg = Config(seed=seed, initial=c.INIT, budget=c.BUDGET, draws=128, candidates=512, refine=2)
    x, detail = select(graph, history, best, cfg)
    fc = forecast(graph.last, x, rows, best)
    if abs(fc['utility'] * fc['usability'] - detail['score']) > 1e-7:
        raise ArithmeticError('Recorded forecast is inconsistent with acquisition')
    detail['forecast'] = fc
    return x, detail
