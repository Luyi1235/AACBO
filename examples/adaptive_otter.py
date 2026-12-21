"""Predefined physical alternatives; update probabilities at each completed MDA."""
from dataclasses import replace

from aacbo import EffectFamily, Graph
from examples.effects_otter import effects_graph

MODES = ("within", "all", "grouped", "terms", "only_offset", "prior", "adaptive",
         "scaled_grouped", "scaled_prior", "calibrated")


def adaptive_graph(base, km, mode, scale=1.):
    if mode not in MODES:
        raise ValueError(mode)
    adaptive = mode in ("prior", "adaptive", "scaled_prior", "calibrated")
    scaled = mode in ("scaled_grouped", "scaled_prior", "calibrated")
    g = effects_graph(base, km, "only_offset" if adaptive else mode.removeprefix("scaled_"))
    nodes = {}
    for name in ("terminal", "gap"):
        spec = g.specs[name]
        e = spec.effects
        def uniform(q):
            return replace(e, share=(q,)*len(e.sd), residual_share=q)
        if not adaptive:
            family = EffectFamily((mode,), (e,), (1.,))
        elif name == "terminal":
            # 0.05 kWh private intercept; 0.20 kWh private slope per unit load.
            varying = replace(e, share=(e.share[0], .99, *e.share[2:]))
            family = EffectFamily(("shared", "offset", "load", "private"),
                                  (uniform(1.), e, varying, uniform(0.)), (.2, .55, .2, .05))
        else:
            partial = effects_graph(base, km, "terms").specs["gap"].effects
            family = EffectFamily(("private", "partial", "shared"),
                                  (e, partial, uniform(1.)), (.65, .30, .05))
        family = replace(family, update=mode not in ("prior", "scaled_prior"),
                         spread=scale if scaled and name == "terminal" else 1.)
        nodes[name] = replace(spec, effects=family)
    paths = {b: [nodes.get(n.name, n) for n in path] for b,path in g.paths.items()}
    return Graph(g.space, paths, g.objective, g.constraints)
