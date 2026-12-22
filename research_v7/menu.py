"""Decision and observation share the same unknown reciprocal response operator."""
from dataclasses import dataclass
import numpy as np
from scipy.special import betainc, betaincinv
from functools import lru_cache


@dataclass(frozen=True)
class Menu:
    # Each row is a legal interface load. Offset is known local compliance.
    F: np.ndarray
    offset: np.ndarray
    L: np.ndarray
    U: np.ndarray

    def __post_init__(self):
        p = self.F.shape[1]
        if (self.F.ndim != 2 or self.offset.shape != (len(self.F),)
                or self.L.shape != (p,p) or self.U.shape != (p,p)
                or not len(self.F) or not np.isfinite(self.F).all()
                or not np.isfinite(self.offset).all()):
            raise ValueError('Incompatible load, cost or response')
        for a in (self.L, self.U-self.L):
            if not np.isfinite(a).all() or not np.allclose(a,a.T,rtol=0.,atol=1e-11):
                raise ValueError('Symmetric finite bounds required')
            np.linalg.cholesky(a)

    def start(self):
        return State(self, self.L.copy(), self.U.copy(), (), (), self.F.shape[1])


@dataclass(frozen=True)
class State:
    menu: Menu
    lo: np.ndarray
    hi: np.ndarray
    history: tuple
    values: tuple
    n: int

    @property
    def best(self):
        return min(self.values, default=np.inf)

    def table(self):
        f = self.menu.F
        low = self.menu.offset+np.sum((f@self.lo)*f, axis=1)
        gram = f@(self.hi-self.lo)@f.T
        return low, (gram+gram.T)/2

    def observe(self, x, response):
        """Only a paid load and its full interface displacement are accepted."""
        if x in self.history or not 0 <= x < len(self.menu.F):
            raise ValueError('Invalid or repeated design')
        f = self.menu.F[x]
        y = np.asarray(response)
        if y.shape != f.shape or not np.isfinite(y).all():
            raise ValueError('Invalid response')
        d, e = y-self.lo@f, self.hi@f-y
        scale = np.linalg.norm(self.menu.U, 2)
        tol = 1.e-9*scale
        def update(a):
            v = f@a
            if v < -tol*(f@f):
                raise ValueError('Incompatible work')
            if v <= 0 or np.linalg.norm(a) <= 1.e-13*scale*np.linalg.norm(f):
                if np.linalg.norm(a) > tol*np.linalg.norm(f):
                    raise ValueError('Incompatible singular observation')
                return 0.
            return np.outer(a, a)/v
        l, u = self.lo+update(d), self.hi-update(e)
        eig = np.linalg.eigvalsh(u-l)
        if eig[0] < -tol:
            raise ValueError('No shared symmetric operator fits this transcript')
        return State(self.menu, l, u, self.history+(int(x),),
                     self.values+(float(f@y+self.menu.offset[x]),),
                     int(np.sum(eig > 1.e-11*scale)))


@lru_cache(maxsize=128)
def nodes(n, k, exponent=0.):
    # Uniform quantile stratification; same alpha nodes across actions.
    a = exponent+(n+1)/2
    return betaincinv(a, a, (np.arange(k)+.5)/k)


def ei(low, d, best, n, exponent=0.):
    a = exponent+(n+1)/2
    u = np.clip((best-low)/np.maximum(d, 1e-40), 0., 1.)
    return np.maximum(0., (best-low)*betainc(a, a, u)-.5*d*betainc(a+1, a, u))


def coordinate(z, n, exponent=0.):
    """CDF for one scaled transverse component, conditional on longitudinal work."""
    # m=n-1, radial density proportional to (1-||u||^2)^(2a+n/2).
    # Integrating m-1 orthogonal coordinates leaves exponent 2a+n-1.
    if n <= 1:
        return (np.asarray(z) >= 0.).astype(float)
    h = n+2*exponent
    return betainc(h, h, np.clip(.5*(1.+z),0.,1.))


def remaining(low, gram, best, n, mode='field', k=16, exponent=0.):
    """Expected count still below the measured incumbent, given each first choice."""
    d = np.maximum(gram.diagonal(), 0.)
    if np.min(d) <= 0 or n < 1:
        raise ValueError('Restrict to unresolved directions')
    alpha = nodes(n, k, exponent)[None, :, None]
    rho = np.clip(np.abs(gram)/np.sqrt(np.outer(d, d)), 0., 1.)
    a = np.sqrt(alpha)*rho[:,None,:]
    s = np.sqrt((1.-alpha)*(1.-rho[:,None,:]**2))
    b = np.minimum(best,low[:,None]+d[:,None]*alpha.ravel())
    margin = (b[:,:,None]-low)/d
    h = np.sqrt(np.maximum(0., margin))
    if mode == 'field':
        scale = np.maximum(s, 1.e-30)
        prob = coordinate((h-a)/scale, n, exponent)-coordinate((-h-a)/scale, n, exponent)
        # Collinear rivals have no transverse random variable.
        prob = np.where(s < 1.e-7, a < h, prob)
    elif mode == 'work':
        prob = np.maximum(0., a-s) < h
    elif mode == 'incumbent':
        prob = margin > 0.
    elif mode == 'information':
        h = np.sqrt(np.maximum((best-low)/d, 0.))
        scale = np.maximum(s, 1.e-30)
        prob = coordinate((h-a)/scale,n,exponent)-coordinate((-h-a)/scale,n,exponent)
    else:
        raise ValueError(mode)
    avg = np.mean(prob, axis=1)
    np.fill_diagonal(avg, 0.)
    return np.sum(avg, axis=1)


def minimax(low, gram, best):
    """Sharp worst remaining simple regret after one admissible experiment."""
    d = gram.diagonal()
    p = np.abs(gram)/np.sqrt(d[:,None])
    q = np.sqrt(np.maximum(d[None,:]-p*p, 0.))
    t = d[:,None]-p*p+q*q
    hyp = np.hypot(t, 2*p*q)
    peak = .5*(1+np.divide(t, hyp, out=np.zeros_like(t), where=hyp>0.))
    z = np.minimum(peak, np.clip((best-low)/d,0.,1.)[:,None])
    l = low+np.maximum(p*np.sqrt(z)-q*np.sqrt(1-z),0.)**2
    diff = np.minimum(best,low[:,None]+d[:,None]*z)-l
    np.fill_diagonal(diff, 0.)
    return diff.max(axis=1)


def choose(state, method, k=16, exponent=0.):
    low, G = state.table()
    tol = 1.e-10*max(abs(state.best) if state.values else 0., float(np.max(abs(low))), 1e-12)
    active = low < state.best-tol
    active[list(state.history)] = False
    ids = np.flatnonzero(active)
    if not len(ids):
        return None
    l, g = low[ids], G[np.ix_(ids,ids)]
    d = np.maximum(g.diagonal(),0.)
    mid = l+d*.5
    if not state.history or method == 'mean':
        return int(ids[mid.argmin()])
    # A known but untested response still requires the final paid check.
    if np.max(d) < tol:
        return int(ids[l.argmin()])
    known = d < tol*1.e-2
    if known.any():
        j = np.argmin(np.where(known,l,np.inf))
        if l[j] <= l.min()+tol:
            return int(ids[j])
    if method == 'lower':
        return int(ids[l.argmin()])
    if method == 'width':
        return int(ids[d.argmax()])
    from .value import expected, greedy
    a = b = 0.
    if method.startswith('ref_'):
        method = method[4:]
        L, U = state.menu.L, state.menu.U
        # Prior mean at the unit-material reference when the endpoints
        # are R/(1+c), R/(1-c). The exponents stay fixed across observations.
        b = (np.trace(U)/np.trace(L)-1)*(len(L)+1)/2
    benefit = greedy(l,d,state.best,state.n,a,b)
    if method == 'ei':
        return int(ids[benefit.argmax()])
    # For deterministic challengers remove redundant dominated points,
    # or verify one if it would remain a candidate.
    if known.any():
        return int(ids[j])
    if method == 'minimax':
        cost = minimax(l,g,state.best)
    elif method in ('gap','count','axial','improve','identity','scalar'):
        cost = expected(l,g,state.best,state.n,a,b,method,k)
    elif method == 'trace':
        cost = -np.sum(g*g,axis=1)/d
    else:
        cost = remaining(l,g,state.best,state.n,method,k,exponent)
    return int(ids[np.lexsort((-benefit, np.round(cost,12)))[0]])
