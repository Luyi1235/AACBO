"""Pre-registered synthetic physical-mechanism heterogeneity tasks for AACBO v0.13.

All responses are generated analytically. This module never imports RCAIDE, reads
flight archives, or accesses the reserved design set.
"""
from functools import lru_cache
from itertools import product

import numpy as np

from aacbo import Graph
from examples.otter import CELLS, problem
from examples.residual_otter import residual_graph
from examples.trend_otter import trend_graph

PACKS = {"nmc": (125, 150, 175), "lfp": (200, 240, 280)}
SPEED = (58.0, 61.5, 65.0, 68.5)
CLIMB = (2.3, 2.7)
SEEDS = tuple(range(3100, 3124))
TASKS = (
    "shared_control",
    "parasite_drag",
    "induced_drag",
    "climb_power",
    "propulsor_rolloff",
    "local_efficiency",
    "mixed_mechanisms",
)
MODES = ("shared_cv", "private_cv", "four_hypothesis", "trend_pair", "binary")
STRUCTURES = {
    "shared_cv": ("shared",),
    "private_cv": ("private",),
    "four_hypothesis": ("shared", "offset", "residual", "private"),
    "trend_pair": ("shared", "residual"),
    "binary": ("shared", "private"),
}
BUDGET, INITIAL, DRAWS = 12, 4, 128
RESIDUAL_FRACTION = 0.013
REVISION = "validation-v013-physical-mechanism-heterogeneity"
EMPTY_MASS_KG = 4127.804798157522
HEIGHT_RATIO = 600.0 / (100.0 * 1000.0)

# Coefficients are fixed before any optimization result is observed. Each
# perturbation acts only on the LFP branch; the shared control has no shift.
TASK_DEFINITIONS = {
    "shared_control": {"mechanism": "none", "branch": None},
    "parasite_drag": {
        "mechanism": "branch-specific parasitic-drag coefficient",
        "branch": "lfp", "delta_kwh_per_dynamic": 12.0,
    },
    "induced_drag": {
        "mechanism": "branch-specific induced-drag coefficient",
        "branch": "lfp", "delta_kwh_per_induced": -18.0,
    },
    "climb_power": {
        "mechanism": "branch-specific climb-power coefficient",
        "branch": "lfp", "delta_kwh_per_dh": 1800.0,
    },
    "propulsor_rolloff": {
        "mechanism": "branch-specific quadratic propulsor-efficiency rolloff",
        "branch": "lfp", "delta_kwh_per_curvature": 55.0,
    },
    "local_efficiency": {
        "mechanism": "localized speed-dependent propulsor-efficiency loss",
        "branch": "lfp", "peak_kwh": 2.8, "center_speed_mps": 65.0,
        "width_mps": 1.6,
    },
    "mixed_mechanisms": {
        "mechanism": "combined parasitic, induced, propulsor and local effects",
        "branch": "lfp", "delta_kwh_per_dynamic": 12.0,
        "delta_kwh_per_induced": -18.0,
        "delta_kwh_per_curvature": 45.0,
        "peak_kwh": 1.8, "center_speed_mps": 65.0, "width_mps": 1.8,
    },
}


def grid():
    """The 48-point matched-mass development grid; no native flight designs."""
    return [
        dict(branch=b, parallel=p, speed=v, climb=h)
        for b, levels in PACKS.items()
        for p, v, h in product(levels, SPEED, CLIMB)
    ]


def physical_features(design):
    """Independent implementation of the physical coordinates used by trend_graph."""
    pack_mass = 120.0 * 1.42 * CELLS[design["branch"]][0] * design["parallel"]
    mass = EMPTY_MASS_KG + pack_mass
    all_pack_masses = [
        120.0 * 1.42 * CELLS[b][0] * p
        for b, levels in PACKS.items() for p in levels
    ]
    mass_ref = EMPTY_MASS_KG + (min(all_pack_masses) + max(all_pack_masses)) / 2
    speed_ref = (SPEED[0] + SPEED[-1]) / 2
    climb_ref = (CLIMB[0] + CLIMB[-1]) / 2
    width = (SPEED[-1] - SPEED[0]) / speed_ref
    dv = design["speed"] / speed_ref - 1.0
    load = (mass / mass_ref) ** 2 - 1.0
    return dict(
        mass=mass,
        dynamic=(1.0 + dv) ** 2 - 1.0,
        induced=(1.0 + load) / (1.0 + dv) ** 2 - 1.0,
        dh=(design["climb"] / climb_ref - 1.0) * HEIGHT_RATIO,
        curvature=dv * dv / width,
        speed_ratio=design["speed"] / 63.0,
    )


def response(task, design):
    """Analytical response bank. Perturbations are mechanism-level, not RCAIDE data."""
    if task not in TASK_DEFINITIONS:
        raise ValueError(f"Unknown task: {task}")
    f = physical_features(design)
    s = f["speed_ratio"]
    terminal = (
        26.0 * s**2
        + 49.0 * (f["mass"] / 5350.0 / s) ** 2
        + 190.0 * (s - 1.0) ** 2
        + 0.2 * (design["climb"] - 2.5)
    )
    definition = TASK_DEFINITIONS[task]
    if design["branch"] == definition["branch"]:
        terminal += definition.get("delta_kwh_per_dynamic", 0.0) * f["dynamic"]
        terminal += definition.get("delta_kwh_per_induced", 0.0) * f["induced"]
        terminal += definition.get("delta_kwh_per_dh", 0.0) * f["dh"]
        terminal += definition.get("delta_kwh_per_curvature", 0.0) * f["curvature"]
        if "peak_kwh" in definition:
            center = definition["center_speed_mps"]
            width = definition["width_mps"]
            terminal += definition["peak_kwh"] * np.exp(
                -((design["speed"] - center) / width) ** 2
            )
    gap = 0.65 * (terminal / 75.0) ** 2 * s
    return dict(values=dict(
        terminal=float(terminal),
        gap=float(gap),
        soc_delta=0.0,
        throttle_excess=float(-0.3 + 0.2 * (s - 1.0)),
    ))


def _base_graph():
    base = problem("private", grid=True, domain=(PACKS.items(), SPEED, CLIMB))
    return trend_graph(base, 100, basis="free")


@lru_cache(None)
def graphs():
    """Five matched sharing policies; only the terminal-energy sharing family varies."""
    base = _base_graph()
    four = residual_graph(base, structure="fallback", scale=RESIDUAL_FRACTION)
    family = four.specs["terminal"].effects
    options = dict(zip(family.names, family.options))
    result = {}
    for mode, names in STRUCTURES.items():
        selected = tuple(options[name] for name in names)
        prior = (1.0,) if len(names) == 1 else (1.0 / len(names),) * len(names)
        updated = family.__class__(
            names=names, options=selected, prior=prior,
            update=family.update, spread=family.spread,
        )
        terminal = four.specs["terminal"].__class__(
            **{**four.specs["terminal"].__dict__, "effects": updated}
        )
        result[mode] = Graph(
            four.space,
            {b: [terminal if n.name == "terminal" else n for n in path]
             for b, path in four.paths.items()},
            four.objective, four.constraints,
        )
    return result


@lru_cache(None)
def data(task):
    """Return graph, points, synthetic responses, lookup, observations and feasible grid."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    graph = graphs()["shared_cv"]
    points = grid()
    bank = [response(task, p) for p in points]
    lookup = {graph.space.key(p): i for i, p in enumerate(points)}
    observations = {
        i: graph.observed(points[i], row["values"])
        for i, row in enumerate(bank)
    }
    feasible = {
        i: row[graph.objective]
        for i, row in observations.items()
        if all(row[name] <= 0.0 for name in graph.constraints)
    }
    if len(points) != 48 or len(lookup) != 48 or not feasible:
        raise ValueError("Invalid v0.13 synthetic grid or no feasible design")
    return graph, points, bank, lookup, observations, feasible
