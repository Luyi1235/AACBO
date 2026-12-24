"""V14: conditional integration for the linked, architecture-dependent physical posterior."""
import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtri_exp, logsumexp, erfcx, ndtr
from aacbo.search import usability
from v13 import linked
from v13.model import groups
from research_v12 import ports

def _log(x):
    with np.errstate(divide='ignore'):
        return np.log(x)

def _minus(x,y):
    """log(exp(x)-exp(y)) where y<=x, including a zero-width interval."""
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.where(x>y,x+np.log(-np.expm1(np.minimum(0.,y-x))),-np.inf)

def _shortfall(z):
    """Log of phi(z)+z*Phi(z). Use the Mills ratio on the negative side."""
    z=np.asarray(z,float)
    f=np.empty_like(z)
    k=(z>=0)
    f[k]=np.log(np.exp(-.5*z[k]**2)/np.sqrt(2*np.pi)+z[k]*ndtr(z[k]))
    h=~k & (z>=-32)
    x=-z[h]
    f[h]=-.5*x*x-.5*np.log(2*np.pi)+np.log1p(-x*np.sqrt(np.pi/2)*erfcx(x/np.sqrt(2)))
    x=-z[z < -32]
    r=1/x**2
    f[z < -32]=-.5*x*x-.5*np.log(2*np.pi)-2*np.log(x)+np.log1p(r*(-3+r*(15+r*(-105+945*r))))
    return f

def _partial(mu,sd,limit,best):
    """Log integral of (best-J)+ over J<=limit for a Gaussian conditional J."""
    if best is None:
        return log_ndtr((limit-mu)/sd)
    cap=np.minimum(best,limit)
    z=(cap-mu)/sd
    extra=np.where(np.isfinite(cap),best-cap,0.)
    return np.logaddexp(_log(extra)+log_ndtr(z),np.log(sd)+_shortfall(z))

def interval_gain(mu,sd,alpha,room,best):
    """Condition J + alpha*J^2 <= room on a sampled depletion residual."""
    mu,sd,a,b=np.broadcast_arrays(mu,sd,alpha,room)
    if np.any(a<0) or np.any(sd<=0):raise ValueError('conditional scale or coefficient')
    disc=1+4*a*b
    root=np.sqrt(np.maximum(disc,0.))
    hi=2*b/(1+root)
    upper=_partial(mu,sd,hi,best)
    active=(a>0)&(disc>0)
    if active.any():
        low=-(1+root[active])/(2*a[active])
        upper[active]=_minus(upper[active],_partial(mu[active],sd[active],low,best))
    return np.where(disc>0,upper,-np.inf)

def fit(rows,seed,mode='Adaptive',draws=128):
    arm={'Adaptive':'Linked','All':'LinkedAll','State':'Linked','Tied':'LinkedTied','Pair':'LinkedPair'}[mode]
    g,h,best=linked.prepare(arm,rows)
    p=g.fit(h,draws,seed)
    if mode=='State':
        p.w=ports.routing(np.zeros((4,4)),'State')
        p.choice=[np.full(draws,i,dtype=int) for i in (0,0,2,0)]
    return g,h,best,p

def _batch(p,points,best,integrate):
    n=len(p.rows); x=pd.DataFrame(p.tp+points)
    mu,K,pack,C,V=getattr(p,"conditional_prior",linked.priors)(x)
    _,est,sd=ports.fit(np.zeros_like(mu),K,p.delta,p.ids,np.arange(n,len(x)))
    avg=[est[i,j].T for i,j in enumerate(p.choice)]
    sig=[sd[i,j].T for i,j in enumerate(p.choice)]
    test=x.iloc[n:]
    C=C[n:,None]; V=V[n:,None]
    alpha=linked.discharge(test,np.ones((len(points),1)))
    center=(mu[0,n:]+pack[n:])[:,None]+avg[0]
    voltage=mu[3,n:,None]+avg[3]
    qres=avg[2]+sig[2]*p.z[2]
    m=center+sig[0]*p.z[0]
    J=linked.energy_mean(test,m)+avg[1]+sig[1]*p.z[1]
    used=J+alpha*J**2+qres
    u=(voltage+sig[3]*p.z[3])/V-1
    reserve=used/C-.35
    violation=np.maximum(m/5670-1,0)+np.maximum(reserve/.35,0)+np.maximum(u,0)
    ok=(violation<=0)
    mc=ok.mean(1) if best is None else (np.maximum(best-J,0)*ok).mean(1)
    Jsd=J.std(1)
    secondary=(1 if best is None else Jsd+1e-9)/(1+violation.mean(1))
    score=_log(mc)
    if integrate:
        # Importance conditioning on feasible mass; integrate out throttle and terminal energy.
        log_pm=log_ndtr((5670-center)/sig[0])
        m_trunc=center+sig[0]*ndtri_exp(log_pm+log_ndtr(p.z[0]))
        log_pu=log_ndtr((V-voltage)/sig[3])
        jm=linked.energy_mean(test,m_trunc)+avg[1]
        log_g=interval_gain(jm,sig[1],alpha,.35*C-qres,best)
        score=logsumexp(log_pm+log_pu+log_g,axis=1)-np.log(J.shape[1])
    if np.any(np.isnan(score)) or np.any(np.isposinf(score)):raise ArithmeticError('Invalid score')
    return np.column_stack((score,secondary,used.mean(1),mc,J.mean(1),Jsd,ok.mean(1),reserve.mean(1)))

def score(p,points,history,best,integrate=True):
    if not points:raise ValueError('Empty pool')
    prob,dist=usability(p.graph.space,points,history)
    table=np.vstack([_batch(p,points[k:k+64],best,integrate) for k in range(0,len(points),64)])
    table[:,0]+=_log(prob);table[:,1]*=prob;table[:,3]*=prob
    return np.column_stack((table,dist))

def ranking(table):
    return np.lexsort((table[:,8],table[:,1],table[:,0]))[::-1]

def details(p,tab,i,best):
    r=tab[i]
    return dict(log_score=float(r[0]) if np.isfinite(r[0]) else None,
        mc_score=float(r[3]),mc_all_zero=bool(np.max(tab[:,3])==0),
        candidates=len(tab),expected_used=float(r[2]),pred_J=float(r[4]),sd_J=float(r[5]),
        sampled_feasible=float(r[6]),pred_soc=.65-float(r[7]),incumbent=best,
        weights={k:v.tolist() for k,v in zip(linked.KEYS,p.w)})
