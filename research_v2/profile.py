"""Exploratory one-kernel alternative with profiled residual correlation."""
from dataclasses import replace
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize_scalar
from aacbo import Config
from aacbo.gp import matern
from aacbo.search import select
from .policy import prepare, PolicyGraph, forecast, propose


def profile(g,h):
    n = g.specs['terminal']
    effect, = n.effects.options
    obs = [g.observed(r['design'],r['values']) for r in h if r['status']=='complete']
    x = np.asarray([[r[k] for k in n.parents] for r in obs])
    b = np.array([r['branch'] for r in obs])
    f = np.column_stack((np.ones(len(x)),x))
    r = np.array([o['terminal'] for o in obs])-n.mean-f@effect.mean
    lin = (f*np.square(effect.sd))@f.T
    base = n.sd**2*matern(x/n.scales,x/n.scales)
    common = lin+base+np.eye(len(x))*n.nugget*n.sd**2
    across = base*(b[:,None]!=b)
    if not across.any() or not r.any():
        return 0., None
    def score(rho):
        L = cholesky(common-(1-rho)*across,lower=True)
        z = solve_triangular(L,r,lower=True)
        return float(np.log(np.diag(L)).sum()+.5*len(x)*np.log(z@z/len(x)))
    # Include both endpoints. Refine each grid-local minimum.
    grid = np.linspace(0.,1.,17)
    val = [score(t) for t in grid]
    candidates = list(zip(val,grid))
    for i in range(1,len(grid)-1):
        if val[i]<=min(val[i-1],val[i+1]):
            fit = minimize_scalar(score,bounds=(grid[i-1],grid[i+1]),method='bounded')
            candidates.append((fit.fun,fit.x))
    loss, rho = min(candidates)
    return float(rho), dict(nll0=val[0],nll1=val[-1],nll=float(loss))


def build(g,h):
    rho, fit = profile(g,h)
    n = g.specs['terminal']
    e = replace(n.effects.options[0],residual_share=rho)
    node = replace(n,effects=replace(n.effects,names=('profile',),options=(e,)))
    paths = {b:[node if v.name=='terminal' else v for v in path] for b,path in g.paths.items()}
    return PolicyGraph(g,paths,True),dict(residual_rho=rho,fit=fit)


def decide(method,rows,seed):
    if method!='P1' or sum(r['status']=='complete' for r in rows)<4:
        return propose('S1' if method=='P1' else method,rows,seed)
    base,h,best = prepare('S1',rows)
    g,diag = build(base,h)
    cfg = Config(seed=seed,initial=12,budget=48,draws=128,candidates=512,refine=2)
    x,d = select(g,h,best,cfg)
    fc = forecast(g.last,x,rows,best)
    assert abs(d['score']-fc['utility']*fc['usability'])<1.e-7
    d.update(forecast=fc,**diag)
    return x,d
