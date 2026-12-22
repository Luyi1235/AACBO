"""Closed-form projection on the survival probability of realized feasible gain."""
from dataclasses import dataclass
import numpy as np


def realized(row,best):
    if not row['feasible'] or row['status']!='complete':
        return 0.
    if best is None:
        return 1.
    if best<=0. or row['objective']<0.:
        raise ValueError("Use a valid lower bound and stop at it")
    return max(0.,(best-row['objective'])/best)


def gains(y,ok,best):
    if best is None:
        return ok.astype(float)
    if best<=0:
        raise ValueError("Lower bound reached")
    return np.clip(1.-y/best,0.,1.)*ok


def dot(a,b):
    """Integral of two empirical survival curves = E min(A,B) for independent draws."""
    b=np.sort(b)
    i=np.searchsorted(b,a)
    return float(np.mean(np.r_[0.,np.cumsum(b)][i]+a*(len(b)-i))/len(b))


def projection(a,b,y):
    """Return squared norm, projection numerator and private loss."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    if (a.ndim!=1 or b.ndim!=1 or not len(a) or not len(b) or
        not (np.all((a>=0)&(a<=1)) and np.all((b>=0)&(b<=1)) and 0<=y<=1)):
        raise ValueError('Bounded gains required')
    aa,bb,ab=dot(a,a),dot(b,b),dot(a,b)
    ay,by=np.minimum(a,y).mean(),np.minimum(b,y).mean()
    d=aa+bb-2*ab
    n=by-ay+aa-ab
    if d<=1.e-14:
        d=n=0.
    return float(d),float(n),float(aa-2*ay+y)


@dataclass
class Ledger:
    d: float=0.
    n: float=0.

    @property
    def weight(self):
        return min(1.,max(0.,self.n/self.d)) if self.d else 0.

    def observe(self,d,n):
        self.d+=d
        self.n+=n
