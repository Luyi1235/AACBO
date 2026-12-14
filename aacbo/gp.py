"""Scalar mechanism GP. Task correlation is a shared plus private covariance."""
from dataclasses import replace
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import softmax
from scipy.spatial.distance import cdist
from .invariance import assess
from .local import LocalPosterior
from .effects import EffectGP, EffectFamily
from .compact import Isolated, standardized


def matern(x, y):
    r = np.sqrt(5.) * cdist(x, y)
    return (1 + r + r*r/3) * np.exp(-r)


class _Component:
    def __init__(self, spec, X, groups, y, rho):
        self.spec = spec
        self.rho = rho
        self.parts = {}
        if not len(y):
            return
        if self.rho == 0:
            for g in np.unique(groups):
                mask = groups == g
                self.parts[g] = self._factor(X[mask], groups[mask], y[mask])
        else:
            self.parts[None] = self._factor(X, groups, y)

    def _correlation(self, a, b):
        if not isinstance(self.rho, dict):
            return np.where(a == b, 1., self.rho)
        corr = np.asarray(a == b, dtype=float)
        for (left, right), strength in self.rho.items():
            corr += strength*((a == left) & (b == right) | (a == right) & (b == left))
        return corr

    def _factor(self, X, groups, y):
        K = matern(X, X) * self._correlation(groups[:, None], groups)
        L = cholesky(K + np.eye(len(y))*self.spec.nugget, lower=True)
        z = (y-self.spec.mean) / self.spec.sd
        alpha = cho_solve((L, True), z)
        nll = .5 * z @ alpha + np.log(np.diag(L)).sum()
        return X, groups, L, alpha, nll

    def project(self, inputs, group):
        p = self.parts.get(group if self.rho == 0 else None)
        if p is None:
            return np.full(len(inputs), self.spec.mean), np.full(len(inputs), self.spec.sd), None
        X, groups, L, alpha, _ = p
        k = matern(X, inputs/self.spec.scales) * self._correlation(groups[:, None], group)
        w = solve_triangular(L, k, lower=True)
        var = np.maximum(0., 1. - np.sum(w*w, axis=0))
        return self.spec.mean + self.spec.sd*(alpha @ k), self.spec.sd*np.sqrt(var), w

    def pair(self, a, b, left, right):
        ma, sa, wa = self.project(a, left)
        mb, sb, wb = self.project(b, right)
        r = np.sqrt(5.) * np.linalg.norm((a-b)/self.spec.scales, axis=1)
        cov = (1+r+r*r/3)*np.exp(-r) * self._correlation(left, right)
        if wa is not None and wb is not None and (left == right or self.rho):
            cov -= np.sum(wa*wb, axis=0)
        cov = np.clip(cov*self.spec.sd**2, -sa*sb, sa*sb)
        return ma, sa, mb, sb, cov


class MechanismGP:
    """Fixed, maximum-evidence, or discrete Bayesian model-averaged task kernel."""
    GRID = (0., .25, .5, .75, 1.)

    def __init__(self, spec, samples, frozen=None, frozen_weights=None):
        self.spec = spec
        X = np.array([s[0] for s in samples], float).reshape(len(samples), len(spec.parents))
        groups = np.array([s[1] for s in samples], dtype=str)
        y = np.array([s[2] for s in samples])
        self.audit = []
        self.structure = {}
        origin = None
        if spec.compact == "isolated":
            self.components = [Isolated(spec, X, groups, y, matern)]
            self.weights, self.rho = np.ones(1), 0.
            return
        if spec.compact is not None:
            self.spec, origin = standardized(spec, X, y)
            spec = self.spec
        if isinstance(spec.effects, EffectFamily):
            family = spec.effects
            self.components = [EffectGP(replace(spec, effects=e), X, groups, y, matern, origin)
                               for e in family.options]
            ll = np.array([c.log_evidence for c in self.components])
            power = float(family.update) if family.evidence_power is None else family.evidence_power
            weights = softmax(np.log(family.prior) + power*ll)
            if frozen_weights is not None:
                fixed = np.asarray(frozen_weights, dtype=float)
                if (fixed.shape != weights.shape or not np.isfinite(fixed).all()
                        or np.min(fixed) < 0 or not np.isclose(fixed.sum(), 1.0, atol=1e-12)):
                    raise ValueError("Invalid frozen structure weights")
                weights = fixed / fixed.sum()
            self.weights = weights
            self.rho = None
            for i, (name, c) in enumerate(zip(family.names, self.components)):
                c.spread = family.spread
                self.structure[name] = dict(prior=family.prior[i], log_evidence=float(ll[i]),
                                            weight=float(self.weights[i]))
            return
        if frozen_weights is not None:
            raise ValueError("Frozen structure weights require an EffectFamily")
        if spec.effects:
            self.components = [EffectGP(spec, X, groups, y, matern)]
            self.weights, self.rho = np.ones(1), None
            return
        X = X/spec.scales
        if spec.local:
            if frozen is not None:
                raise ValueError("Local evidence cannot be frozen as a scalar correlation")
            local = LocalPosterior(spec, X, groups, y, _Component, matern)
            self.components = [local]
            self.weights = np.ones(1)
            self.audit, self.rho = local.audit, None
            return
        if spec.guard is not None:
            self.audit = assess(spec, X, groups, y, matern) if frozen is None else frozen
            choices = ({tuple(r["pair"]): r["rho"] for r in self.audit},)
        elif spec.rho in ("auto", "average"):
            _, counts = np.unique(groups, return_counts=True)
            choices = self.GRID if spec.rho == "average" or sum(counts >= 2) >= 2 else (.5,)
        else:
            choices = (spec.rho,)
        self.components = [_Component(spec, X, groups, y, r) for r in choices]
        nll = np.array([sum(p[-1] for p in c.parts.values()) for c in self.components])
        if spec.rho == "auto":
            self.components = [self.components[int(nll.argmin())]]
            nll = np.zeros(1)
        self.weights = softmax(-nll)
        self.rho = (None if self.audit else float(self.weights @ [c.rho for c in self.components]))

    @property
    def parts(self):
        return self.components[int(self.weights.argmax())].parts

    def predict(self, inputs, group):
        moments = [c.project(inputs, group)[:2] for c in self.components]
        mu, sd = np.array(moments).transpose(1, 0, 2)
        mean = self.weights @ mu
        return mean, np.sqrt(self.weights @ (sd**2 + (mu-mean)**2))

    def assignments(self, uniforms):
        return np.searchsorted(self.weights.cumsum()[:-1], uniforms, side="right")

    def compare(self, left, right, threshold=10.):
        """Pairwise evidence from observations only. None denotes abstention."""
        if not np.isfinite(threshold) or threshold <= 1 or left == right:
            raise ValueError("Compare different hypotheses at odds greater than one")
        delta = self.structure[left]["log_evidence"] - self.structure[right]["log_evidence"]
        limit = np.log(threshold)
        return dict(left=left, right=right, log_bayes_factor=delta, threshold=threshold,
                    supported=left if delta >= limit else right if delta <= -limit else None)

    def explain(self, inputs, group):
        """Model-averaged conditional mean and posterior variance decomposition."""
        if not self.spec.effects:
            raise ValueError("Physical contributions require an effects model")
        pieces = [c.explain(inputs, group) for c in self.components]
        contributions = {k: sum(w*p[k] for w,p in zip(self.weights,pieces)) for k in pieces[0]}
        mu, sd = np.array([c.project(inputs, group)[:2] for c in self.components]).transpose(1,0,2)
        mean = self.weights @ mu
        return dict(contributions=contributions, mean=mean, within=self.weights @ (sd**2),
                    between=self.weights @ ((mu-mean)**2))
