"""Finite alternative/ordinal strata with branch-specific continuous domains."""
from dataclasses import dataclass
from math import isfinite, prod
from typing import Callable

import numpy as np
from scipy.stats import qmc


@dataclass(frozen=True)
class Real:
    low: float
    high: float

    def __post_init__(self):
        if not (isfinite(self.low) and isfinite(self.high) and self.low < self.high):
            raise ValueError("Invalid bounds")


class Space:
    def __init__(self, branches: dict[str, dict[str, Real | tuple]],
                 legal: Callable[[dict], bool] = lambda x: True):
        self.branches = {b: dict(d) for b, d in branches.items()}
        self.legal = legal
        self.levels = {}
        self.names = set()
        bounds = {}
        for b, dims in self.branches.items():
            if not isinstance(b, str) or not b or "branch" in dims:
                raise ValueError("Invalid branch or reserved dimension")
            self.names.update(dims)
            levels = {}
            for name, d in dims.items():
                if isinstance(d, Real):
                    values = (d.low, d.high)
                else:
                    if not isinstance(d, tuple) or not d or len(set(d)) != len(d):
                        raise ValueError(f"Expected distinct ordinal levels for {name}")
                    values = levels[name] = d
                if not all(isfinite(v) for v in values):
                    raise ValueError(name)
                bounds.setdefault(name, []).extend(values)
            self.levels[b] = levels
        if not self.levels:
            raise ValueError("Empty space")
        self.bounds = {k: (min(v), max(v)) for k, v in sorted(bounds.items())}

    def canonical(self, x):
        if x.get("branch") not in self.branches or set(x) - self.names - {"branch"}:
            raise ValueError(f"Unknown branch or variable: {x}")
        out = {"branch": x["branch"]}
        for k, d in self.branches[x["branch"]].items():
            if k not in x or not isfinite(x[k]):
                raise ValueError(f"Missing or invalid active variable: {k}")
            if isinstance(d, Real):
                if not d.low <= x[k] <= d.high:
                    raise ValueError(f"{k} outside bounds")
                out[k] = float(x[k])
            else:
                if x[k] not in d:
                    raise ValueError(f"Illegal {k} level")
                out[k] = d[d.index(x[k])]
        if not self.legal(out):
            raise ValueError("Design violates known constraints")
        return out

    def key(self, x):
        return tuple(self.canonical(x).items())

    def encode(self, x):
        """Mask and globally normalized active values for distance and validity."""
        x = self.canonical(x)
        z = [float(b == x["branch"]) * .35 for b in self.branches]
        for name, (a, b) in self.bounds.items():
            z.extend((float(name in x), (x.get(name, a) - a) / (b - a or 1)))
        return z

    def strata(self, rng, limit, incumbent, branches=None):
        for branch in self.levels if branches is None else branches:
            levels = self.levels[branch]
            count = prod(map(len, levels.values()))
            if count <= limit:
                indices = range(count)
            else:
                indices = rng.choice(count, limit, replace=False)
                if incumbent and incumbent["branch"] == branch:
                    i = 0
                    for k, domain in levels.items():
                        i = i*len(domain) + domain.index(incumbent[k])
                    if i not in indices:
                        indices[-1] = i
            for i in indices:
                base = {"branch": branch}
                for k, domain in reversed(levels.items()):
                    i, digit = divmod(int(i), len(domain))
                    base[k] = domain[digit]
                yield base

    def pool(self, rng, per_stratum, seen, centers=None, radius=1., limit=32, incumbent=None,
             cap=None, visits=None):
        points = {}
        if centers is None:
            branches = list(self.branches)
            if cap is not None:
                rng.shuffle(branches)
                branches.sort(key=lambda b: (not (incumbent and incumbent["branch"] == b),
                                             (visits or {}).get(b, 0)))
            bases = []
            for b in branches:
                batch = list(self.strata(rng, limit, incumbent, [b]))
                if cap is not None:
                    rng.shuffle(batch)
                    if incumbent and incumbent["branch"] == b:
                        batch.sort(key=lambda x: not all(incumbent[k] == v for k, v in x.items()))
                bases.append(batch)
            centers_to_try = [batch[i] for i in range(max(map(len, bases)))
                              for batch in bases if i < len(batch)]
        else:
            centers_to_try = centers
        for pos, base in enumerate(centers_to_try):
            n = per_stratum
            if cap is not None:
                remaining = cap - len(points)
                if remaining <= 0:
                    break
                n = min(n, max(1, remaining // (len(centers_to_try)-pos)))
            dims = {k: d for k, d in self.branches[base["branch"]].items() if isinstance(d, Real)}
            sampler = qmc.LatinHypercube(len(dims), seed=int(rng.integers(2**31)))
            for u in sampler.random(n if dims else 1):
                x = dict(base)
                for (k, d), t in zip(dims.items(), u):
                    a, b = d.low, d.high
                    if centers is not None:
                        r = radius * (b - a)
                        a, b = max(a, base[k]-r), min(b, base[k]+r)
                    x[k] = float(a + t*(b-a))
                if self.legal(x):
                    key = self.key(x)
                    if key not in seen:
                        points[key] = dict(key)
        return list(points.values())
