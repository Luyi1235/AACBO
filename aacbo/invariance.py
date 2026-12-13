"""Conservative physical compatibility and predictive utility checks."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Guard:
    pairs: tuple[tuple[str, str], ...]
    tolerance: float
    radius: float = .45
    minimum: int = 2

    def __post_init__(self):
        names = [b for pair in self.pairs for b in pair]
        if not names or any(len(p) != 2 for p in self.pairs) or len(set(names)) != len(names):
            raise ValueError("Each branch may occur in only one comparison per mechanism")
        if (not np.isfinite([self.radius, self.tolerance]).all() or
                min(self.radius, self.tolerance) <= 0 or type(self.minimum) is not int or self.minimum < 2):
            raise ValueError("Invalid physical equivalence rule")


def _loo(K, z):
    # Exact leave-one-observation-out predictive log density, up to a constant.
    L = cholesky(K, lower=True)
    Q = cho_solve((L, True), np.eye(len(z)))
    precision = Q.diagonal()
    return .5*(np.log(precision) - (Q @ z)**2 / precision)


def assess(spec, X, groups, y, kernel):
    """X is already in node-specific length-scale units. Compare only matched support."""
    result = []
    for a, b in spec.guard.pairs:
        ia, ib = (np.flatnonzero(groups == g) for g in (a, b))
        dist = cdist(X[ia], X[ib])
        pairs = []
        if dist.size:
            nearest = dist.argmin(axis=0)
            pairs = [(ia[i], ib[j]) for i, j in enumerate(dist.argmin(axis=1))
                     if nearest[j] == i and dist[i, j] <= spec.guard.radius]
        info = dict(pair=[a, b], matches=len(pairs), rho=0., reason="insufficient_overlap")
        result.append(info)
        if len(pairs) < spec.guard.minimum:
            continue
        keep = np.r_[ia, ib]
        u, labels = X[keep], groups[keep]
        z = (y[keep]-spec.mean)/spec.sd
        K = kernel(u, u)
        noise = np.eye(len(z))*spec.nugget
        same = labels[:, None] == labels
        base = _loo(K*same+noise, z)
        # Compare at the same parent coordinates, using only the opposite branch.
        differences, sides = [], []
        for target, source in ((0, ib), (1, ia)):
            dst = np.array([pair[target] for pair in pairs])
            sides.append(np.flatnonzero(np.isin(keep, dst)))
            A = kernel(X[source], X[source]) + np.eye(len(source))*spec.nugget
            w = cho_solve((cholesky(A, lower=True), True), y[source]-spec.mean)
            differences.extend(abs(y[dst] - spec.mean - kernel(X[dst], X[source]) @ w))
        info["max_discrepancy"] = float(max(differences))
        if info["max_discrepancy"] > spec.guard.tolerance:
            info["reason"] = "physical_disagreement"
            continue
        # Both directions must gain relative to conditioning on their own data only.
        info["reason"] = "no_bidirectional_gain"
        best = 0.
        for rho in (.25, .5, .75, 1.):
            delta = _loo(K*np.where(same, 1., rho)+noise, z)-base
            gain = [float(delta[side].mean()) for side in sides]
            if min(gain) > best:
                best = min(gain)
                info.update(rho=rho, gains=gain, reason="accepted")
    return result
