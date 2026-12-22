"""Two-step planning. All scores are improvements in the original cost unit."""
from typing import NamedTuple
import numpy as np
from scipy.special import ndtr
from research_v5.operator import outer, inner
from research_v5.value import gain


class Future(NamedTuple):
    w: np.ndarray             # ordinary report weights
    first: np.ndarray         # immediate payoff per report
    b: np.ndarray             # new feasible incumbent
    mu: np.ndarray            # (report, remaining designs)
    sd: np.ndarray            # marginal standard deviations given ordinary report
    cap: np.ndarray
    D: np.ndarray             # rows map whitened extra signals to remaining means

    def ordinary(self):
        return gain(self.mu, self.sd, self.cap, self.b[:, None])

    def base(self):
        return float(self.w @ (self.first + self.ordinary().max(axis=1)))


def future(e, x, k, l=None):
    """Integrate J and optionally W. Extra observation blocks follow in e."""
    if e.n < 2 or e.best is None or e.best <= 0 or len(e.mean) % e.n:
        raise ValueError('Need a positive incumbent, at least two designs and aligned blocks')
    ids = np.arange(x, len(e.mean), e.n)
    L = np.linalg.cholesky(e.cov[np.ix_(ids, ids)])
    A = np.linalg.solve(L, e.cov[ids, :e.n]).T
    z, w = outer(e.mean[x], L[0, 0], e.best, e.cap[x], k)
    j = e.mean[x] + L[0, 0]*z
    if l is None:
        Z = z[:, None]
    else:
        t, p = inner(1, l)
        Z = np.column_stack((np.repeat(z, l), np.tile(t.ravel(), len(z))))
        w, j = np.outer(w, p).ravel(), np.repeat(j, l)
    first = (j <= e.cap[x])*np.clip(e.best-j, 0., e.best)
    y = np.delete(np.arange(e.n), x)
    B = A[y, :Z.shape[1]]
    var = e.cov.diagonal()[y] - (B*B).sum(axis=1)
    if np.any(var <= 0):
        raise ValueError('Singular ordinary posterior')
    f = Future(w, first, e.best-first, e.mean[y]+Z@B.T, np.sqrt(var),
               e.cap[y], A[y, Z.shape[1]:])
    return f, L[Z.shape[1]:, Z.shape[1]:]


def project(f, L, directions):
    """Physical readout w^T T, including sensor noise already in Cov(T|F)."""
    u = np.atleast_2d(directions) @ L
    length = np.linalg.norm(u, axis=1)
    if np.any(length == 0):
        raise ValueError('Null readout')
    return (u / length[:, None]) @ f.D.T


def phi(x):
    return np.exp(-0.5*x*x)/np.sqrt(2*np.pi)


def coefficients(f, order):
    """Orthonormal Hermite coefficients of the *realized* capped improvement."""
    if order < 1:
        raise ValueError('Positive expansion order required')
    m, s, b = f.mu, f.sd, f.b[:, None]
    c = np.minimum(f.cap, b)
    u = (c-m)/s
    lo = np.minimum(-m/s, u)
    Fl, Fu = ndtr(lo), ndtr(u)
    pl, pu = phi(lo), phi(u)
    width = Fu-Fl
    h = b-m
    second = (b*b*Fl + (h*h+s*s)*width + (s*s*lo-2*s*h)*pl
              - (s*s*u-2*s*h)*pu)
    a0 = f.ordinary()
    # Derivative of the payoff has both a slope and a jump at an active cap.
    jump = b-np.maximum(c, 0.)
    a = []
    prev_l, prev_u = np.zeros_like(pl), np.zeros_like(pu)
    area = width
    for k in range(1, order+1):
        a.append(-(s*area+jump*pu)/np.sqrt(k))
        area = (pl-pu)/np.sqrt(k)
        prev_l, pl = pl, (lo*pl-np.sqrt(k-1)*prev_l)/np.sqrt(k)
        prev_u, pu = pu, (u*pu-np.sqrt(k-1)*prev_u)/np.sqrt(k)
    rem = np.maximum(second-a0*a0-sum(v*v for v in a), 0.)
    return a0, a, rem


def bounds(f, order=6, precomputed=None):
    """No integration over the extra trace. Bounds condition on the outer rule."""
    q, a, tail = coefficients(f, order) if precomputed is None else precomputed
    order = len(a)
    r = f.D / f.sd[:, None]
    norm2 = (r*r).sum(axis=1)
    if np.max(norm2) > 1+1e-8:
        raise ValueError('Signal explains more than marginal variance')
    norm2 = np.minimum(norm2, 1.)
    p = q.argmax(axis=1)
    rows = np.arange(len(p))
    def ref(v):
        return v[rows, p, None]
    gap = ref(q)-q
    dot = r[p] @ r.T
    v1 = np.sum((a[0][:, :, None]*r - ref(a[0])[:, :, None]*r[p, None, :])**2, axis=2)
    sd = np.sqrt(v1)
    z = gap/np.maximum(sd, 1e-100)
    affine = np.maximum(0., sd*phi(z)-gap*ndtr(-z))
    rest = np.zeros_like(gap)
    for k, coef in enumerate(a[1:], 2):
        term = coef**2 * norm2**k
        rest += np.maximum(0., term + ref(term) - 2*coef*ref(coef)*dot**k)
    residual = np.sqrt(tail*norm2**(order+1))
    rest += (residual+ref(residual))**2
    rest[rows, p] = 0.
    # E[(X-d)+] = (E|X-d|-d)/2. Bound the absolute value two ways.
    radius = .5*np.sqrt(rest)
    lo = np.maximum(0., affine-radius)
    hi = np.minimum(affine+radius, .5*(np.sqrt(gap**2+v1+rest)-gap))
    hi = np.minimum(hi, q)
    base = float(f.w @ (f.first+ref(q).ravel()))
    return dict(base=base, lower=base+float(f.w @ lo.max(axis=1)),
                proposal=base+float(f.w @ affine.max(axis=1)),
                upper=base+float(f.w @ np.minimum(hi.sum(axis=1), f.b-ref(q).ravel())))


def integrate(f, nodes, weights, chunk=48):
    """Control variate: keep the ordinary winner unless the report changes the action."""
    q = f.ordinary()
    p = q.argmax(axis=1)
    d = np.asarray(nodes) @ f.D.T
    var = f.sd**2 - np.sum(f.D**2, axis=1)
    if np.min(var) < -1e-8:
        raise ValueError('Invalid conditional covariance')
    s = np.sqrt(np.maximum(var, 0.))
    value = drift = 0.
    for start in range(0, len(q), chunk):
        i = slice(start, start+chunk)
        m = f.mu[i, None, :]+d
        g = gain(m, s, f.cap, f.b[i, None, None])
        keep = g[np.arange(len(m)), :, p[i]]
        value += f.w[i] @ (g.max(axis=2)-keep) @ weights
        drift += f.w[i] @ (keep@weights-q[i].max(axis=1))
    return float(f.w@(f.first+q.max(axis=1))+value), float(drift)


def plan(f, order):
    return integrate(f, *inner(f.D.shape[1], order))
