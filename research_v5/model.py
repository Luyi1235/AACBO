"""Finite-set joint law. Inputs are evaluated histories and candidate designs only."""
from typing import NamedTuple
import numpy as np
from scipy.linalg import cholesky,cho_solve,solve_triangular
from scipy.special import expit
from aacbo.gp import matern
from research_v4.bridge import graph
from research_v4.truss import gp
from experiment_c_20261218 import c4_problem as c


class Field(NamedTuple):
    mean: np.ndarray
    cov: np.ndarray

    @property
    def var(self):
        return self.cov.diagonal()


class Law(NamedTuple):
    work: tuple
    loss: Field
    prob: np.ndarray
    gate: tuple
    cap: np.ndarray
    best: float | None
    labels: np.ndarray


def fit(K,y,nugget,center=0.):
    """Latent posterior and profile evidence at fixed physical covariates."""
    n=len(y)
    L=cholesky(K[:n,:n]+nugget*np.eye(n),lower=True)
    a=cho_solve((L,True),y-center)
    z=solve_triangular(L,K[:n,n:],lower=True)
    q=max(float((y-center)@a/n),1.e-16)
    S=K[n:,n:]-z.T@z
    # A tiny prediction jitter makes Gaussian densities defined at aliased inputs.
    cov=q*((S+S.T)*.5+np.eye(len(S))*nugget*1.e-6)
    f=Field(center+a@K[:n,n:],cov)
    if np.min(f.var)<=0:
        raise ArithmeticError("Nonpositive predictive variance")
    return f,-np.log(L.diagonal()).sum()-.5*n*np.log(q)


def aux(X,y,same=1.):
    return fit(matern(X,X)*same,np.asarray(y),1.e-4,np.mean(y))[0]


def build(rows,points,mission,prior=.5):
    """H=0 invariant W, H=1 independent W. R is private under both."""
    if not 0<prior<1 or not points:
        raise ValueError('Need candidates and a nondegenerate prior')
    valid=[r for r in rows if r['status']=='complete']
    designs=[r['design'] for r in valid]+list(points)
    n=len(valid)
    lab=np.array([x['branch'] for x in designs])
    if not set(lab[n:])<=set(lab[:n]):
        raise ValueError('Initialize active branches')
    mask=lab[:,None]==lab
    y,w=(np.array([r[k] for r in valid]) for k in ('objective','work'))
    if not np.isfinite(y+w).all():
        raise ValueError('All completed rows must report work and objective')
    if mission=='truss':
        X=np.array([x['z'] for x in designs])
        kernel=gp(X[:n],lab[:n],y)
        gate=(aux(X/.5,[r['stress'] for r in valid],mask),)
        cap=np.full(len(points),np.inf)
    else:
        post,_=graph(rows,mission,'S1',128,77)
        kernel,=post.models['terminal'].components
        s,ar,t,e,v=(np.array([x[key] for x in designs])
                    for key in ('area','ar','taper','eta','speed'))
        geom=np.column_stack([(s-39)/6,(ar-10)/2,(t-1)/.45,e*(1-t)/.225])
        mass=aux(geom/.5,[r['airframe'] for r in valid])
        pack=np.array([c.CELLS[x['branch']][0]*120*1.42*x['parallel'] for x in designs])
        limits=Field(mass.mean+pack[n:]-5670,mass.cov)
        # Training rows use measured mass. Unseen designs use the airframe GP mean.
        dyn=(v/64.5)**2*s/39
        m=pack+np.r_[[r['airframe'] for r in valid],mass.mean]
        climb=np.array([x['climb'] for x in designs])
        k,h=mission
        X=np.column_stack([dyn-1,(m/5670)**2/dyn*10/ar-1,
            (climb/2.9-1)*h/(1000*k),(v/64.5-1)**2/(19/64.5),1-t,e*(1-t),
            np.radians([x['twist'] for x in designs]),s/39-1,ar/10-1])
        np.testing.assert_allclose(X[:n],kernel.x,atol=1.e-10)
        state=X/np.array(kernel.spec.scales)
        throttle=aux(state[:,:3],[r['constraints']['throttle'] for r in valid])
        gate=(limits,throttle)
        frac=.35 if mission==(102,750) else .5
        rated=np.array([c.CELLS[x['branch']][1]*120*3.6*x['parallel']/1000 for x in designs])
        used=np.array([r['constraints']['reserve'] for r in valid])+frac
        # Freeze the proxy of non-terminal consumption within the two-action lookahead.
        overhead=aux(np.c_[state[:,:3],rated/100],used*rated[:n]-y,mask)
        cap=frac*rated[n:]-overhead.mean
    K=kernel.kernel(X,X,True)
    noise=kernel.spec.nugget*kernel.spec.sd**2
    a,la=fit(K,w,noise)
    b,lb=fit(K*mask,w,noise)
    residual,_=fit(K*mask,y-w,noise)
    p=expit(la-lb+np.log(prior/(1-prior)))
    incumbent=min((r['objective'] for r in valid if r['feasible']),default=None)
    return Law((a,b),residual,np.array([p,1-p]),gate,cap,incumbent,lab[n:])


def single(law,shared):
    """Same posterior families, but with the regime fixed for both stages."""
    return law._replace(prob=np.array([float(shared),float(not shared)]))
