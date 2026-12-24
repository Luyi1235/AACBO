"""Conditional transfer on a sparse graph of mechanism-specific hypotheses."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .invariance import _loo


@dataclass(frozen=True)
class Link:
    left: str
    right: str
    prior: float
    rationale: str
    trusted: bool = False

    def __post_init__(self):
        if (not self.left or not self.right or self.left == self.right or
                not 0 < self.prior < 1 or not self.rationale.strip() or type(self.trusted) is not bool):
            raise ValueError("Specify two distinct paths, prior in (0,1) and physical rationale")


@dataclass(frozen=True)
class Local:
    """One common physical interface; missing edges are private by construction."""
    inputs: tuple[tuple[str, str], ...]
    output_unit: str
    links: tuple[Link, ...]
    bandwidth: float = 1.
    adaptive: bool = True
    protect: bool = True
    reserve: bool | str = False

    def __post_init__(self):
        pairs = {frozenset((e.left, e.right)) for e in self.links}
        if (not self.links or len(pairs) != len(self.links) or type(self.adaptive) is not bool or
                type(self.protect) is not bool or
                (type(self.reserve) is not bool and self.reserve != "evidence") or
                (self.reserve == "evidence" and not self.adaptive) or
                not np.isfinite(self.bandwidth) or self.bandwidth <= 0 or
                not self.output_unit.strip() or any(not u.strip() for _, u in self.inputs)):
            raise ValueError("Missing units, invalid bandwidth or duplicate link")


class Evidence:
    """Inputs are in GP length-scale units. No response thresholds in physical units."""
    def __init__(self, spec, link, X, groups, y, private, kernel):
        self.link = link
        self.bandwidth = spec.local.bandwidth
        self.adaptive = spec.local.adaptive
        self.trust = 1.
        self.sides = []
        names = (link.left, link.right)
        ids = [np.flatnonzero(groups == b) for b in names]
        counts = [len(np.unique(X[i], axis=0)) for i in ids]
        self.audit = dict(pair=list(names), distinct=counts, prior=link.prior, trusted=link.trusted,
                          reason="insufficient_support")
        if min(counts) < (1 if link.trusted else 2):
            return
        if not self.adaptive:
            self.audit.update(reason="prior_only" if link.trusted else "private_only")
            return
        keep = np.concatenate(ids)
        # Duplicate parent states do not create additional independent votes.
        u, labels = X[keep], groups[keep]
        z = (y[keep]-spec.mean)/spec.sd
        K = kernel(u, u)
        noise = np.eye(len(u))*spec.nugget
        gain = _loo(K+noise, z) - _loo(K*(labels[:, None] == labels)+noise, z)
        for target, source in (names, names[::-1]):
            mask = labels == target
            x = u[mask]
            mu, sd, _ = private.project(x*spec.scales, source)
            variance = (sd/spec.sd)**2
            err = (z[mask]-(mu-spec.mean)/spec.sd)**2 / (variance+spec.nugget)
            _, inv, n = np.unique(x, axis=0, return_inverse=True, return_counts=True)
            info = np.clip(1-variance, 0., 1.) / n[inv.reshape(-1)]
            self.sides.append((x, info, gain[mask], err))
        if link.trusted and spec.local.protect:
            # Negative transfer anywhere challenges the *global* prior, not local support.
            worst = min(float(info @ g)/(1+info.sum()) for _, info, g, _ in self.sides)
            self.trust = float(np.exp(np.clip(worst, -50., 0.)))
        self.audit.update(reason="local", mean_loo_gain=[float(s[2].mean()) for s in self.sides],
                          retained_trust=self.trust,
                          mean_squared_z=[float(s[3].mean()) for s in self.sides])

    def score(self, query):
        if not self.adaptive and self.link.trusted:
            return np.full(len(query), self.link.prior/(1-self.link.prior))
        if not self.sides:
            return np.zeros(len(query))
        scores, trusted_scores = [], []
        for x, info, gain, err in self.sides:
            r = cdist(query, x)/self.bandwidth
            w = np.maximum(1-r*r, 0.)**2 * info
            support = w.sum(axis=1)
            # Shrink weak evidence. Penalize disagreement beyond predictive variance.
            excess = np.maximum(w @ err - support, 0.) / (1+support)
            local_gain = w @ gain
            scores.append(np.maximum(local_gain, 0.) * np.exp(-.5*excess))
            if self.link.trusted:
                trusted_scores.append(np.exp(np.clip(local_gain-.5*excess, -50., 10.)))
        evidence = np.minimum(*scores)
        if self.link.trusted:
            evidence = self.trust*np.minimum(*trusted_scores) + (1-self.trust)*evidence
        return (self.link.prior / (1-self.link.prior)) * evidence


class LocalPosterior:
    """Moment-matched GP with independent private and edge-specific latent processes."""
    def __init__(self, spec, X, groups, y, component, kernel):
        self.spec = spec
        self.private = component(spec, X, groups, y, 0.)
        self.parts = self.private.parts
        self.edges = {}
        self.audit = []
        for link in spec.local.links:
            evidence = Evidence(spec, link, X, groups, y, self.private, kernel)
            self.audit.append(evidence.audit)
            if evidence.sides or evidence.audit["reason"] == "prior_only":
                pair = (link.left, link.right)
                mask = np.isin(groups, pair)
                pooled = component(spec, X[mask], groups[mask], y[mask], 1.)
                self.edges[pair] = (evidence, pooled)
                if spec.local.reserve == "evidence":
                    log_bf = sum(self.parts[b][-1] for b in pair)-pooled.parts[None][-1]
                    evidence.audit["log_bf"] = float(log_bf)

    def weights(self, inputs, group, private_sd=None):
        q = np.asarray(inputs)/self.spec.scales
        raw = {(group,): np.ones(len(q))}
        for pair, (evidence, _) in self.edges.items():
            if group in pair:
                raw[pair] = evidence.score(q)
        total = sum(raw.values())
        weights = {key: v/total for key, v in raw.items()}
        if self.spec.local.reserve and len(weights) > 1:
            if private_sd is None:
                private_sd = self.private.project(np.asarray(inputs), group)[1]
            floor = np.clip((private_sd/self.spec.sd)**2, 0., 1.)
            if self.spec.local.reserve == "evidence":
                # Project relative edge weights onto a common borrowing budget.
                # Each active edge votes to release only its own share of the floor.
                discount = sum(w*np.exp(-max(0., self.edges[k][0].audit["log_bf"]))
                               for k,w in weights.items() if len(k) == 2)
                floor *= np.divide(discount, 1-weights[group,], out=np.ones_like(floor),
                                   where=weights[group,] < 1.)
                floor = np.clip(floor, 0., 1.)
            borrowed = sum(w for k, w in weights.items() if len(k) == 2)
            factor = np.minimum(1., np.divide(1-floor, borrowed,
                                              out=np.ones_like(floor), where=borrowed > 0))
            for k in weights:
                if len(k) == 2:
                    weights[k] *= factor
            weights[group,] = 1-borrowed*factor
        return weights

    def _moments(self, inputs, group):
        terms = {}
        private = self.private.project(inputs, group)
        for key, weight in self.weights(inputs, group, private[1]).items():
            if not weight.any():
                continue
            expert = self.private if len(key) == 1 else self.edges[key][1]
            mu, sd, _ = private if len(key) == 1 else expert.project(inputs, group)
            terms[key] = (weight, mu, sd, expert)
        mean = sum(w*m for w, m, _, _ in terms.values())
        var = sum(w*(s*s+(m-mean)**2) for w, m, s, _ in terms.values())
        return mean, np.sqrt(var), terms

    def project(self, inputs, group):
        mu, sd, _ = self._moments(inputs, group)
        return mu, sd, None

    def pair(self, a, b, left, right):
        ma, sa, ta = self._moments(a, left)
        mb, sb, tb = self._moments(b, right)
        cov = np.zeros_like(ma)
        for key in ta:
            if key not in tb:
                continue
            wa, ua, _, expert = ta[key]
            wb, ub, _, _ = tb[key]
            c = expert.pair(a, b, left, right)[-1]
            # Each term is a diagonally scaled PSD kernel plus an outer product.
            cov += np.sqrt(wa*wb)*(c+(ua-ma)*(ub-mb))
        return ma, sa, mb, sb, np.clip(cov, -sa*sb, sa*sb)

    def _correlation(self, left, right):
        # Exact identity shortcut in Posterior.contrast only.
        return float(left == right)
