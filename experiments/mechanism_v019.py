"""Frozen v0.19 analytical tasks for decision value of mechanism evidence."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
import math

from aacbo import EffectFamily, Graph
from examples.otter import CELLS, problem
from examples.trend_otter import trend_graph
from examples.residual_otter import residual_graph

PACKS = {"nmc": (128, 148, 168, 188), "lfp": (198, 228, 258, 288)}
SPEED = tuple(float(v) for v in range(56, 73, 2))
CLIMB = (2.0, 2.5, 3.0)
SEEDS = tuple(range(4300, 4312))
INITIAL, BUDGET, DRAWS = 4, 16, 128
FANTASIES, SHORTLIST = 4, 3
FRACTION = .013
REVISION = "v019-decision-aware-mechanism-value"
# kind, truth scope, fixed amplitude. "both" denotes a genuinely shared mechanism.
DEFINITIONS = {
    "shared_curvature": ("shared_curvature", "both", 1.25),
    "nmc_hotspot_gain": ("nmc_hotspot_gain", "nmc", .055),
    "lfp_hotspot_loss": ("lfp_hotspot_loss", "lfp", .060),
    "branch_slope_split": ("branch_slope_split", "split", 1.8),
    "opposite_mass_speed": ("opposite_mass_speed", "split", 2.8),
    "lfp_energy_offset": ("lfp_energy_offset", "lfp", 1.5),
}
TASKS = tuple(DEFINITIONS)
MODES = (
    "tau0_myopic", "tau1_myopic",
    "tau0_lookahead", "tau1_lookahead",
    "tau0_mechanism_voi", "tau1_mechanism_voi",
)
MODE_POWER = {name: (0. if name.startswith("tau0_") else 1.) for name in MODES}
MODE_VALUE = {
    "tau0_myopic": "myopic", "tau1_myopic": "myopic",
    "tau0_lookahead": "continuation", "tau1_lookahead": "continuation",
    "tau0_mechanism_voi": "mechanism_voi", "tau1_mechanism_voi": "mechanism_voi",
}


def grid():
    return [dict(branch=b, parallel=p, speed=v, climb=h)
            for b, levels in PACKS.items() for p, v, h in product(levels, SPEED, CLIMB)]


def response(task, p):
    kind, scope, amplitude = DEFINITIONS[task]
    kg, _ = CELLS[p["branch"]]
    mass = 4127.804798157522 + 120. * 1.42 * kg * p["parallel"]
    v, h = p["speed"], p["climb"]
    s, u = v / 64., (v - 64.) / 8.
    z, c = (mass - 5350.) / 500., (h - 2.5) / .5
    terminal = 29. * s*s + 45. * (mass / 5350. / s)**2 + 165. * (s - 1.)**2 + .4 * (h - 2.5)
    throttle = .73 + .45 * (s - 1.) + .13 * c + .055 * z
    eta = 1.
    branch = p["branch"]

    if kind == "shared_curvature":
        terminal += amplitude * math.sin(1.2*u + .5*z) * math.cos(.85*c)
    elif kind == "nmc_hotspot_gain" and branch == "nmc":
        eta = 1. + amplitude * math.exp(-((v - 66.) / 2.0)**2 - .45*c*c)
    elif kind == "lfp_hotspot_loss" and branch == "lfp":
        eta = 1. - amplitude * math.exp(-((v - 68.) / 1.9)**2 - .4*c*c)
    elif kind == "branch_slope_split":
        terminal += (amplitude if branch == "nmc" else -amplitude) * u
    elif kind == "opposite_mass_speed":
        terminal += (amplitude if branch == "nmc" else -amplitude) * z * u
    elif kind == "lfp_energy_offset" and branch == "lfp":
        terminal += amplitude

    if not .7 <= eta <= 1.3:
        raise ValueError("Invalid relative efficiency")
    terminal /= eta
    throttle /= eta
    gap = .65 * (terminal / 75.)**2 * s
    if terminal <= 0 or gap < 0 or throttle < 0:
        raise ValueError("Invalid analytical response")
    return dict(values=dict(terminal=float(terminal), gap=float(gap),
                            soc_delta=0., throttle_excess=float(throttle - 1.)))


@lru_cache(None)
def base_graph():
    root = problem("private", grid=True, domain=(PACKS.items(), SPEED, CLIMB))
    return residual_graph(trend_graph(root, 100, basis="free"),
                          structure="fallback", scale=FRACTION)


@lru_cache(None)
def graphs():
    base = base_graph()
    spec = base.specs["terminal"]
    lookup = dict(zip(spec.effects.names, spec.effects.options))
    result = {}
    for mode in MODES:
        family = EffectFamily(
            ("shared", "residual"),
            (lookup["shared"], lookup["residual"]),
            (.5, .5), update=True, evidence_power=MODE_POWER[mode],
        )
        terminal = replace(spec, effects=family)
        result[mode] = Graph(
            base.space,
            {b: [terminal if n.name == "terminal" else n for n in path]
             for b, path in base.paths.items()},
            base.objective, base.constraints,
        )
    return result


@lru_cache(None)
def data(task):
    if task not in TASKS:
        raise ValueError("Unknown v0.19 task: " + task)
    base = base_graph()
    points = grid()
    bank = [response(task, p) for p in points]
    lookup = {base.space.key(p): i for i, p in enumerate(points)}
    obs = {i: base.observed(p, bank[i]["values"]) for i, p in enumerate(points)}
    valid = {i: o[base.objective] for i, o in obs.items()
             if all(o[k] <= 0. for k in base.constraints)}
    if len(points) != 216 or len(lookup) != 216 or not valid:
        raise ValueError("Invalid fixed grid or no feasible design: " + task)
    return base, points, bank, lookup, obs, valid
