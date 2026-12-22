"""A branch can lend measured work without lending terminal electricity.

All output kernels below have the same geometry and fixed regularizer as S1.
Variance parameters used in the two endpoints are matched on the target branch.
"""
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from research_v2.policy import prepare
from research_v2.profile import build
from research_v2.benchmark import adapted


class Projection(NamedTuple):
    alpha: np.ndarray
    scale2: float


def project(L,y):
    a=cho_solve((L,True),y)
    return Projection(a,max(0.,float(y@a/len(y))))


@dataclass
class Bridge:
    """Shared input kernel. Endpoints coincide identically without other branches."""
    pooled: object
    target: object
    branch: str
    W: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        p=self.pooled
        t=self.target
        if p.spec.mean or any(p.effects.mean):
            raise ValueError("The adapter requires zero prior means")
        if p.spec!=t.spec:
            raise ValueError('Use identical kernels for the two populations')
        mask=p.labels==self.branch
        if not mask.any() or not np.array_equal(p.x[mask],t.x):
            raise ValueError('Missing or misaligned target history')
        w,j=self.W[mask],self.y[mask]
        self.w_all=project(p.L,self.W)
        self.w=project(t.L,w)
        self.j=project(t.L,j)
        self.beta=(float(w@self.j.alpha)/len(j)/self.w.scale2 if self.w.scale2 else 0.)
        self.frac=(min(1.,self.beta**2*self.w.scale2/self.j.scale2)
                   if self.j.scale2 else 0.)

    def predict(self,x):
        def terms(g):
            k=g.kernel(g.x,x,True)
            z=solve_triangular(g.L,k,lower=True)
            var=g.kernel(x,x,True,paired=True)-np.sum(z*z,axis=0)
            return k,np.maximum(0.,var)
        a,u=terms(self.target)
        c,v=terms(self.pooled)
        mu=self.j.alpha@a
        sigma=np.sqrt(self.j.scale2*u)
        change=self.beta*(self.w_all.alpha@c-self.w.alpha@a)
        sigma_work=np.sqrt(self.j.scale2*((1.-self.frac)*u+self.frac*v))
        return (mu,sigma),(mu+change,sigma_work)


def graph(rows,mission,kind,draws,seed):
    km,h=mission
    label=kind if kind in ('R1','I1','Network') else 'S1'
    g,hist,best=(prepare(label,rows) if mission==(102,750)
                 else adapted(label,rows,km,h))
    if kind=='P1':
        g,_=build(g,hist)
    return g.fit(hist,draws,seed),best


def bridges(post,rows):
    from aacbo.effects import EffectGP
    from aacbo.gp import matern
    pooled,=post.models['terminal'].components
    valid=[r for r in rows if r['status']=='complete']
    W=np.array([r['work'] for r in valid])
    y=np.array([r['objective'] for r in valid])
    if not np.isfinite(W).all() or not np.isfinite(y).all():
        raise ValueError('Missing or invalid physical trace')
    obj={}
    for b in post.graph.space.branches:
        mask=pooled.labels==b
        if mask.any():
            t=EffectGP(pooled.spec,pooled.x[mask],pooled.labels[mask],y[mask],matern)
            obj[b]=Bridge(pooled,t,b,W,y)
    return obj
