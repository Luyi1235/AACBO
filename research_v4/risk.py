"""An explicit break-even test for transfer error in a linear functional."""
from copy import copy
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_solve, cholesky
from .bridge import Bridge, project


@dataclass
class Risk:
    link: Bridge

    def __post_init__(self):
        p=self.link.pooled
        self.target=t=p.labels==self.link.branch
        self.donor=d=~t
        if not d.any():
            raise ValueError("Need another branch for transfer risk")
        K=p.L@p.L.T
        B=K[d][:,t]
        self.C=K[d][:,d]-B@cho_solve((self.link.target.L,True),B.T)
        z=self.link.W[d]-B@self.link.w.alpha
        x=p.x[d]/p.spec.scales
        self.M=p.matern(x,x)
        L=cholesky(self.C,lower=True)
        self.s2=self.link.w.scale2
        excess=float(z@cho_solve((L,True),z)-len(z)*self.s2)
        self.tau2=max(0.,excess/float(np.trace(cho_solve((L,True),self.M))))

    def coherent(self):
        """Model the same discrepancy inside donor GP covariance instead."""
        if not self.tau2:
            return self.link
        if not self.s2:
            raise ValueError('Positive target work scale required')
        l=self.link
        p=copy(l.pooled)
        K=p.L@p.L.T
        K[np.ix_(self.donor,self.donor)]+=self.tau2/self.s2*self.M
        p.L=cholesky(K,lower=True)
        # Bridge recomputes alpha from this Cholesky factor; p.project is not used.
        return Bridge(p,l.target,l.branch,l.W,l.y)

    def terms(self,h=None):
        if h is None:
            return self.s2*np.trace(self.C),self.tau2*np.trace(self.M)
        return max(0.,self.s2*(h@self.C@h)),max(0.,self.tau2*(h@self.M@h))

    def influence(self,x,derivative):
        """Derivative of the utility w.r.t. the donor work labels, scales fixed."""
        p=self.link.pooled
        k=p.kernel(p.x,x,True)
        return self.link.beta*cho_solve((p.L,True),k@derivative)[self.donor]


def shrink(v,b):
    return float(v/(v+b)) if v+b>0 else 0.


def split(link):
    """Simple additive comparator: J=W+(J-W). Separate GP scales."""
    a=copy(link)
    t=link.pooled.labels==link.branch
    r=project(link.target.L,link.y[t]-link.W[t])
    total=link.w.scale2+r.scale2
    a.j=link.j._replace(scale2=total)
    a.frac=link.w.scale2/total if total else 0.
    a.beta=1.
    return a


def gradient(z,sd,gain,p):
    """Normal mean score identity. Equal-weight integration over parent draws."""
    return p*np.divide(z*gain,sd,out=np.zeros_like(gain),where=sd>0)/len(gain)


def switch(a,c,i,j,terms):
    """Choose between the private and work nominees only. Ties keep i."""
    v,b=map(float,terms)
    w=shrink(v,b)
    margin=w*(c[j]-c[i])-(1-w)*(a[i]-a[j])
    return dict(chosen=j if margin>0 else i,weight=w,margin=margin,benefit=v,bias=b)
