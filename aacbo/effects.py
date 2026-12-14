"""Joint GP with separate shared and path-specific coefficients per physical term."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular


@dataclass(frozen=True)
class Effects:
    # Intercept followed by one coefficient per supplied dimensionless feature.
    mean: tuple[float, ...]
    sd: tuple[float, ...]
    share: tuple[float, ...]
    residual_share: float

    def __post_init__(self):
        if (not self.sd or len(self.mean) != len(self.sd) or len(self.share) != len(self.sd)
                or not np.isfinite([*self.sd,*self.mean,*self.share,self.residual_share]).all()
                or min(self.sd) < 0 or not all(0 <= q <= 1 for q in (*self.share,self.residual_share))):
            raise ValueError("Invalid coefficient prior")


@dataclass(frozen=True)
class EffectFamily:
    """Alternative sharing structures with identical one-path priors."""
    names: tuple[str, ...]
    options: tuple[Effects, ...]
    prior: tuple[float, ...]
    update: bool = True
    spread: float = 1.
    # Power applied to log marginal evidence for generalized Bayesian model weights.
    # None preserves the historical update=True/False behavior.
    evidence_power: float | None = None

    def __post_init__(self):
        if (not self.names or len(set(self.names)) != len(self.names)
                or not all(isinstance(n, str) and n for n in self.names)
                or len(self.options) != len(self.names) or len(self.prior) != len(self.names)
                or not np.isfinite(self.prior).all() or min(self.prior) <= 0
                or not np.isclose(sum(self.prior), 1.) or not np.isfinite(self.spread)
                or self.spread <= 0 or not isinstance(self.update, bool)
                or (self.evidence_power is not None and
                    (not np.isfinite(self.evidence_power) or not 0. <= self.evidence_power <= 1.))):
            raise ValueError("Invalid sharing hypotheses, probabilities or predictive scale")
        if any(e.mean != self.options[0].mean or e.sd != self.options[0].sd for e in self.options):
            raise ValueError("Sharing alternatives must have identical within-path priors")


class EffectGP:
    def __init__(self, spec, x, labels, y, matern, origin=None):
        self.spec, self.matern = spec, matern
        self.effects = spec.effects
        self.x, self.labels = x, labels
        self.origin = origin
        self.F = self.features(x)
        self.parts = {}
        self.log_evidence = 0.
        self.spread = 1.
        if len(y):
            K = self.kernel(x, x, labels[:,None] == labels)
            self.L = cholesky(K+np.eye(len(y))*spec.nugget*spec.sd**2, lower=True)
            centered = y-self.F@self.effects.mean-spec.mean
            self.alpha = cho_solve((self.L, True), centered)
            self.log_evidence = float(-.5*(centered@self.alpha + len(y)*np.log(2*np.pi))
                                      - np.log(np.diag(self.L)).sum())
            self.parts[None] = (x,labels,self.L,self.alpha)
        else:
            self.alpha = np.empty(0)

    def features(self, x):
        if self.origin is not None:
            x = x-self.origin
        return np.column_stack((np.ones(len(x)), x))

    def kernel(self, x, y, same, paired=False):
        f, g = self.features(x), self.features(y)
        e = self.effects
        variance = np.square(e.sd)
        share = np.asarray(e.share)
        def linear(v):
            return (f*g)@v if paired else (f*v)@g.T
        a,b = x/self.spec.scales, y/self.spec.scales
        if paired:
            r = np.sqrt(5.)*np.linalg.norm(a-b,axis=1)
            base = (1+r+r*r/3)*np.exp(-r)
        else:
            base = self.matern(a,b)
        return (linear(variance*share) + same*linear(variance*(1-share)) +
                self.spec.sd**2*base*np.where(same,1.,e.residual_share))

    def project(self, inputs, group):
        x = np.asarray(inputs)
        mu = self.features(x)@self.effects.mean+self.spec.mean
        var = self.kernel(x,x,True,paired=True)
        w = np.zeros((0,len(x)))
        if self.parts:
            k = self.kernel(self.x,x,self.labels[:,None]==group)
            w = solve_triangular(self.L,k,lower=True)
            mu += self.alpha@k
            var -= (w*w).sum(axis=0)
        return mu, self.spread*np.sqrt(np.maximum(0.,var)), w

    def pair(self,a,b,left,right):
        ma,sa,wa = self.project(a,left)
        mb,sb,wb = self.project(b,right)
        c = self.kernel(a,b,left==right,paired=True)-(wa*wb).sum(axis=0)
        return ma,sa,mb,sb,np.clip(self.spread**2*c,-sa*sb,sa*sb)

    def _correlation(self,left,right):
        return float(left==right or (self.effects.residual_share==1 and
                                     all(q==1 or s==0 for q,s in zip(self.effects.share,self.effects.sd))))

    def explain(self, inputs, group):
        """Conditional posterior mean contributions in response units."""
        x = np.asarray(inputs)
        e = self.effects
        f = self.features(x)
        s = np.asarray(e.share)
        v = np.square(e.sd)
        shared = v*s*(self.F.T@self.alpha)
        private = v*(1-s)*(self.F.T@(self.alpha*(self.labels==group)))
        k = self.spec.sd**2*self.matern(self.x/self.spec.scales,x/self.spec.scales)
        return dict(prior=self.spec.mean+f@e.mean, shared=f*shared, private=f*private,
                    residual_shared=e.residual_share*(self.alpha@k),
                    residual_private=(1-e.residual_share)*((self.alpha*(self.labels==group))@k))
