"""One-dimensional integration for expected residual certificate loss."""
import numpy as np
from scipy.special import betainc, betaincinv, betaln
from functools import lru_cache


def shapes(n, a, b):
    return a+(n+1)/2, b+(n+1)/2


@lru_cache(maxsize=64)
def samples(n, a, b, order):
    u = (np.arange(order)+.5)/order
    return betaincinv(*shapes(n,a,b), u)


def moments(l, r, h):
    # Z on [-1,1] with density proportional to (1-z^2)^(h-1).
    u, v = np.clip(l,-1.,1.), np.clip(r,-1.,1.)
    p = betainc(h,h,(v+1)*.5)-betainc(h,h,(u+1)*.5)
    c = np.exp(-betaln(.5,h))
    A, B = c*(1-u*u)**h, c*(1-v*v)**h
    return p, (A-B)/(2*h), (p+u*A-v*B)/(2*h+1)


def expected(low, gram, best, n, a, b, method, order):
    """Posterior mean of sum_j [B_next - lower_next(j)]+ or its count analogue."""
    d = gram.diagonal()
    alpha = samples(n,a,b,order)[None,:,None]
    rho = np.clip(np.abs(gram)/np.sqrt(np.outer(d, d)),0.,1.)
    t = np.sqrt(alpha)*rho[:,None,:]
    s = np.sqrt((1-alpha)*(1-rho[:,None,:]**2))
    budget = np.minimum(best,low[:,None]+d[:,None]*alpha.ravel())
    gap = (budget[:,:,None]-low)/d
    if method == 'identity':
        gap = np.broadcast_to((best-low)/d,gap.shape)
    if method in ('gap','count','identity'):
        limit = np.sqrt(np.maximum(gap,0.))
        den = np.maximum(s,1e-20)
        z = n+a+b
        l, u = (-limit-t)/den, (limit-t)/den
        if method == 'count':
            p = betainc(z,z,np.clip((u+1)*.5,0.,1.))-betainc(z,z,np.clip((l+1)*.5,0.,1.))
            raw = np.where(s < 1e-7,t < limit,p)
        else:
            p, m1, m2 = moments(l,u,z)
            raw = (gap-t*t)*p-2*t*s*m1-s*s*m2
    elif method == 'scalar':
        raw = gap-np.maximum(t-s,0.)**2
    elif method == 'axial':
        raw = gap-t**2
    elif method == 'improve':
        raw = gap
    else:
        raise ValueError(method)
    avg = np.mean(np.maximum(raw,0.),axis=1)
    np.fill_diagonal(avg,0.)
    return avg.sum(axis=1) if method == 'count' else avg@d


def greedy(low,d,best,n,a,b):
    p,q = shapes(n,a,b)
    u = np.clip((best-low)/np.maximum(d,1e-40),0.,1.)
    return np.maximum(0.,(best-low)*betainc(p,q,u)-d*p/(p+q)*betainc(p+1,q,u))
