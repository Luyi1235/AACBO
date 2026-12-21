"""AACBO 1.0. Aircraft protocol. Importing this module never reads responses."""
from dataclasses import replace
from itertools import product

import numpy as np
from aacbo import Config, Graph, Known, Optimizer
from examples.layer2_otter import fixed_terminal_pair
from examples.otter import problem
from examples.residual_otter import residual_graph
from examples.trend_otter import trend_graph

VERSION = "AACBO-1.0.0"
ROUTES = (96, 103, 107, 111)
DOMAIN = ((("nmc", (125, 135, 150, 165, 180)), ("lfp", (180, 195, 210, 225, 240))),
          (58.5, 61.5, 64.5, 67.5), (2.25, 2.75))
FRACTION = 0.013101397732592125  # development calibration, 97 and 109 km


def designs(domain=DOMAIN):
    packs, speeds, climbs = domain
    return [dict(branch=b, parallel=p, speed=v, climb=h) for b, levels in packs
            for p, v, h in product(levels, speeds, climbs)]


def scale_rule(graph, points):
    """Compute terminal-parent ranges from the known DAG and designs alone.

    Never evaluate a Learned node or use its observed value to set the prior.
    Raise rather than silently substituting an unknown feature.
    """
    spec = graph.specs["terminal"]
    raw = spec.effects.options[0].sd
    inputs = []
    for point in points:
        values = graph.space.canonical(point)
        nodes = {n.name:n for n in graph.paths[point["branch"]]}
        def known(key):
            if key not in values:
                node = nodes[key]
                if not isinstance(node, Known):
                    raise ValueError("Scale rule requires known design feature: "+key)
                values[key] = float(node.fn(*(known(k) for k in node.parents)))
            return values[key]
        inputs.append([known(k) for k in spec.parents])
    x = np.asarray(inputs)
    if not np.isfinite(x).all() or not len(x):
        raise ValueError("Invalid domain features")
    spans = np.ptp(x, axis=0)
    sd = (raw[0],) + tuple(float(max(s, spec.sd/w)) if w > 0 else s
                           for s,w in zip(raw[1:],spans))
    return dict(parents=list(spec.parents),raw=list(raw),scaled=list(sd),
                spans=spans.tolist(),residual_sd=spec.sd)


def aircraft_graph(km, domain=DOMAIN):
    base = problem("private", grid=True, domain=domain)
    trend = trend_graph(base, km, basis="free")
    graph = fixed_terminal_pair(residual_graph(trend, structure="fallback", scale=FRACTION))
    spec = graph.specs["terminal"]
    sd = tuple(scale_rule(graph, designs(domain))["scaled"])
    family = replace(spec.effects, options=tuple(replace(o, sd=sd) for o in spec.effects.options))
    terminal = replace(spec, effects=family)
    return Graph(graph.space, {b: [terminal if n.name == "terminal" else n for n in path]
                               for b, path in graph.paths.items()}, graph.objective, graph.constraints)


def optimizer(km, seed, checkpoint=None):
    if km not in ROUTES:
        raise ValueError("Unknown formal route")
    cfg = Config(seed=seed, initial=4, budget=16, draws=128, refine=0, strata_limit=80)
    return Optimizer(aircraft_graph(km), cfg, revision=f"{VERSION}-{km}km", checkpoint=checkpoint)
