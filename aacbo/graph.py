"""Branch-specific DAGs with explicit observed nodes and exact equations."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from .gp import MechanismGP
from .effects import Effects, EffectFamily
from .compact import POLICIES
from .invariance import Guard
from .local import Local


@dataclass(frozen=True)
class Known:
    name: str
    parents: tuple[str, ...]
    fn: Callable


@dataclass(frozen=True)
class Learned:
    name: str
    parents: tuple[str, ...]
    scales: tuple[float, ...]
    mean: float
    sd: float
    rho: float | str = 1.
    nugget: float = .0025
    guard: Guard | None = None
    local: Local | None = None
    effects: Effects | EffectFamily | None = None
    compact: str | None = None

    def __post_init__(self):
        if self.compact is not None and (self.compact not in POLICIES or self.rho != 1.):
            raise ValueError("Specify one compact policy without another sharing strategy")
        if not self.parents or len(self.scales) != len(self.parents):
            raise ValueError(f"Missing kernel scales: {self.name}")
        if not np.isfinite([self.mean, self.sd, self.nugget, *self.scales]).all():
            raise ValueError("Non-finite prior")
        if min(self.sd, self.nugget, *self.scales) <= 0:
            raise ValueError("Prior scale, nugget and length scales must be positive")
        if self.guard is not None and self.rho != "guarded":
            raise ValueError("Specify rho='guarded' with a Guard")
        if self.rho == "guarded" and self.guard is None:
            raise ValueError("Missing physical equivalence rule")
        if (self.local is not None) != (self.rho == "local"):
            raise ValueError("Specify rho='local' and a Local interface together")
        if self.local and tuple(k for k, _ in self.local.inputs) != self.parents:
            raise ValueError("Physical interface must follow the declared parent order")
        if (self.effects is not None) != (self.rho == "effects"):
            raise ValueError("Specify rho='effects' with Effects")
        e = self.effects.options[0] if isinstance(self.effects, EffectFamily) else self.effects
        if e and len(e.sd) != 1+len(self.parents):
            raise ValueError("Include the intercept and one coefficient per parent")
        if self.rho not in ("auto", "average", "guarded", "local", "effects") and not 0 <= self.rho <= 1:
            raise ValueError("Invalid cross-branch correlation")

    @classmethod
    def mechanism(cls, name, parents, *, policy="compact", scales=None, mean=0., sd=1.):
        """Declare comparable inputs in common units. Scales are cold-start fallbacks."""
        parents = tuple(parents)
        if policy not in POLICIES:
            raise ValueError("Unknown compact policy")
        return cls(name, parents, (1.,)*len(parents) if scales is None else tuple(scales),
                   mean, sd, compact=policy)


class Graph:
    def __init__(self, space, paths, objective, constraints):
        self.space = space
        self.objective = objective
        self.constraints = dict(constraints)  # violation <= 0; value is a normalization scale
        if any(not np.isfinite(s) or s <= 0 for s in constraints.values()):
            raise ValueError("Invalid violation scale")
        if set(paths) != set(space.branches):
            raise ValueError("Define a path for each branch")
        self.paths, self.specs = {}, {}
        for branch, path in paths.items():
            known = set(space.branches[branch])
            remaining = list(path)
            order = self.paths[branch] = []
            while remaining:
                node = next((n for n in remaining if known.issuperset(n.parents)), None)
                if node is None or node.name in known or node.name == "branch":
                    raise ValueError(f"Missing, cyclic or duplicate node in {branch}")
                if isinstance(node, Learned):
                    if self.specs.setdefault(node.name, node) != node:
                        raise ValueError(f"Incompatible shared node {node.name}")
                order.append(node)
                known.add(node.name)
                remaining.remove(node)
            if not known.issuperset({objective, *constraints}):
                raise ValueError(f"Incomplete outputs on {branch}")
        for spec in self.specs.values():
            if spec.local:
                for link in spec.local.links:
                    if any(spec not in self.paths.get(b, ()) for b in (link.left, link.right)):
                        raise ValueError(f"Inactive or unknown local mechanism: {spec.name}")
                for name, unit in spec.local.inputs:
                    parent = self.specs.get(name)
                    if parent and parent.local and parent.local.output_unit != unit:
                        raise ValueError(f"Inconsistent unit for {name} -> {spec.name}")
            if spec.guard:
                for pair in spec.guard.pairs:
                    if any(spec not in self.paths.get(b, ()) for b in pair):
                        raise ValueError(f"Inactive or unknown mechanism in {pair}: {spec.name}")

    def observed(self, design, values):
        x = self.space.canonical(design)
        path = self.paths[x["branch"]]
        if set(values) != {n.name for n in path if isinstance(n, Learned)}:
            raise ValueError("Return exactly the active measured nodes")
        for n in path:
            v = values[n.name] if isinstance(n, Learned) else n.fn(*(x[k] for k in n.parents))
            x[n.name] = float(v)
            if not np.isfinite(x[n.name]):
                raise ValueError(f"Non-finite {n.name}")
        return x

    def fit(self, history, draws, seed, *, frozen=None, frozen_weights=None):
        data = {name: [] for name in self.specs}
        for row in history:
            if row["status"] != "complete":
                continue
            x = self.observed(row["design"], row["values"])
            for node in self.paths[x["branch"]]:
                if isinstance(node, Learned):
                    data[node.name].append(([x[k] for k in node.parents], x["branch"], x[node.name]))
        if frozen_weights is not None and not set(frozen_weights).issubset(self.specs):
            raise ValueError("Unknown mechanism in frozen structure weights")
        models = {k: MechanismGP(n, data[k], (frozen or {}).get(k),
                                 (frozen_weights or {}).get(k))
                  for k, n in self.specs.items()}
        return Posterior(self, models, draws, seed)


class Posterior:
    def __init__(self, graph, models, draws, seed):
        self.graph, self.models, self.draws = graph, models, draws
        if draws < 2 or draws & (draws-1):
            raise ValueError("draws must be a power of two >= 2")
        self.seed = seed
        # Reserve identical Sobol coordinates for one-option experimental controls.
        mixed = [k for k, m in models.items()
                 if len(m.components) > 1 or isinstance(m.spec.effects, EffectFamily)
                 or m.spec.compact == "isolated"]
        sampler = qmc.Sobol(max(1, 2*len(models)+len(mixed)), scramble=True, seed=seed)
        u = sampler.random_base2(int(np.log2(draws)))
        normals = ndtri(np.clip(u[:, :2*len(models)], 1e-14, 1-1e-14)).T
        self.z = dict(zip(models, normals))
        self.innovation = dict(zip(models, normals[len(models):]))
        self.choice = {k: models[k].assignments(u[:, 2*len(models)+i]) for i, k in enumerate(mixed)}

    def _sample_node(self, name, inputs, branch):
        result = np.empty((len(inputs), self.draws))
        for i, component in enumerate(self.models[name].components):
            mask = self.choice[name] == i if name in self.choice else slice(None)
            if name in self.choice and not mask.any():
                continue
            x = inputs if inputs.shape[1] == 1 else inputs[:, mask, :]
            mu, sd, _ = component.project(x.reshape(-1, x.shape[-1]), branch)
            result[:, mask] = mu.reshape(x.shape[:2]) + sd.reshape(x.shape[:2])*self.z[name][mask]
        return result

    def sample(self, points):
        """One branch per batch. Common random numbers for pointwise acquisition."""
        points = [self.graph.space.canonical(p) for p in points]
        b = points[0]["branch"]
        if any(p["branch"] != b for p in points):
            raise ValueError("Mixed path batch")
        values = {k: np.array([p[k] for p in points])[:, None] for k in points[0] if k != "branch"}
        for node in self.graph.paths[b]:
            parents = [values[k] for k in node.parents]
            if isinstance(node, Known):
                v = np.asarray(node.fn(*parents), dtype=float)
                v = np.broadcast_to(v, (len(points), max((a.shape[1] for a in parents), default=1)))
            else:
                a = np.stack(np.broadcast_arrays(*parents), axis=-1)
                v = self._sample_node(node.name, a, b)
            if not np.isfinite(v).all():
                raise ValueError(f"Non-finite posterior for {node.name}")
            values[node.name] = v
        return {k: np.broadcast_to(v, (len(points), self.draws)) for k, v in values.items()}

    def local_weights(self, design):
        """Average over parent uncertainty at the selected design, before observing it."""
        branch = design["branch"]
        nodes = [n for n in self.graph.paths[branch] if isinstance(n, Learned) and n.local]
        if not nodes:
            return {}
        draws = self.sample([design])
        result = {}
        for n in nodes:
            inputs = np.column_stack([draws[k][0] for k in n.parents])
            weights = self.models[n.name].components[0].weights(inputs, branch)
            result[n.name] = [dict(paths=list(key), weight=float(w.mean())) for key, w in weights.items()]
        return result

    def contrast(self, before, after):
        """Paired posterior under two legal root assignments, after minus before."""
        left, right = (self.graph.space.canonical(p) for p in (before, after))
        a, b = left["branch"], right["branch"]
        first = {k: v[0] for k, v in self.sample([left]).items()}
        shared = {n.name for n in self.graph.paths[a] if isinstance(n, Learned)}
        second = {k: np.full(self.draws, v) for k, v in right.items() if k != "branch"}
        for node in self.graph.paths[b]:
            name = node.name
            parents = [second[k] for k in node.parents]
            if isinstance(node, Known):
                value = np.broadcast_to(node.fn(*parents), (self.draws,))
            elif name not in shared:
                value = self._sample_node(name, np.stack(parents, axis=1)[None, :, :], b)[0]
            else:
                x = np.column_stack([first[k] for k in node.parents])
                y = np.column_stack(parents)
                value = np.empty(self.draws)
                ids = self.choice.get(name, np.zeros(self.draws, dtype=int))
                for i, component in enumerate(self.models[name].components):
                    mask = ids == i
                    if not mask.any():
                        continue
                    _, sa, mb, sb, cov = component.pair(x[mask], y[mask], a, b)
                    gain = np.divide(cov, sa, out=np.zeros_like(sa), where=sa > 0)
                    residual = np.sqrt(np.maximum(0., sb**2 - gain**2))
                    value[mask] = mb + gain*self.z[name][mask] + residual*self.innovation[name][mask]
                    if component._correlation(a, b) == 1:
                        same = mask & (x == y).all(axis=1)
                        value[same] = first[name][same]
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite contrast for {name}")
            second[name] = value
        return {k: second[k]-first[k] for k in (self.graph.objective, *self.graph.constraints)}
