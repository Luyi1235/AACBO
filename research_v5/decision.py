"""Actions only use the history, coordinates, and one paid outcome for the second move."""
import numpy as np
from scipy.special import ndtr
from .model import Field,build,single
from .value import gain,forecast,bayes,entropy,evaluate
from .problems import paired_indices


def moment(law):
    """A strong one-Gaussian control. Preserve both moments of the mechanism mixture."""
    p=law.prob
    f,g=law.work
    m=p[0]*f.mean+p[1]*g.mean
    k=p[0]*f.cov+p[1]*g.cov+p[0]*p[1]*np.outer(f.mean-g.mean,f.mean-g.mean)
    h=Field(m,k)
    return law._replace(work=(h,h),prob=np.array([1.,0.]))


def choose_at(values,options):
    if not len(options):
        raise ValueError('Empty action set')
    return int(max(options,key=lambda i:(values[i],-i)))


def plan(rows,points,mission,seed,power=4,order=7,count=12,prior=.5,controls=True):
    law=build(rows,points,mission,prior)
    ei=forecast(law)[0]
    tab=evaluate(law,seed,count,power,order)
    def pick(field):
        return choose_at({k:r[field] for k,r in tab.items()},tab)
    moves=dict(Full=pick('full'),Ordinary=pick('ordinary'),Hidden=pick('ordinary'),
               Regime=pick('regime_only'),EI=int(ei.argmax()),Identify=pick('classification'))
    pairs=paired_indices(rows,points)
    if pairs:
        moves['Pair']=choose_at(ei,pairs)
        var=sum(p*g.var for p,g in zip(law.prob,law.work))
        moves['PairVar']=choose_at(var,pairs)
    laws={}
    if controls:
        laws=dict(Moment=moment(law),Pooled=single(law,True),Private=single(law,False))
        for name,other in laws.items():
            if name=='Moment':
                # Same first and second action sets, same integration nodes.
                from .value import at
                cand={i:at(other,i,np.delete(np.arange(len(points)),i),seed,power,order)['full'] for i in tab}
                moves[name]=choose_at(cand,tab)
            else:
                moves[name]=int(forecast(other)[0].argmax())
    return moves,law,laws,tab,ei,pairs


def second(law,x,row,read=True):
    """Analytic posterior update for a second choice, without a hyperparameter refit."""
    W,R,p,gates,cap,best,_=law
    if row['status']!='complete':
        scores=forecast(law)[0]
        scores[x]=-np.inf
        return int(scores.argmax()),float(p[0])
    j=row['objective']
    if row['feasible'] and best is not None:
        best=min(best,j)
    if row['feasible'] and best is None:
        # First-feasible objective has saturated. Spend the remaining call on EI.
        best=j
    if 'stress' in row:
        measured=[row['stress']]
    else:
        measured=[row['constraints'][k] for k in ('overweight','throttle')]
    ok=np.ones(len(cap))
    for gate,v in zip(gates,measured,strict=True):
        m,var=cond(gate,x,v)
        ok*=ndtr(-m/np.sqrt(var))
    if read:
        w=row['work']
        weights=bayes(p,w,np.array([m.mean[x] for m in W]),np.array([m.var[x] for m in W]))
        mr,vr=cond(R,x,j-w)
        dist=[(u+mr,t+vr) for u,t in (cond(m,x,w) for m in W)]
    else:
        J=[Field(m.mean+R.mean,m.cov+R.cov) for m in W]
        weights=bayes(p,j,np.array([m.mean[x] for m in J]),np.array([m.var[x] for m in J]))
        dist=[cond(m,x,j) for m in J]
    vals=sum(q*gain(mu,np.sqrt(v),cap,best) for q,(mu,v) in zip(weights,dist))*ok
    vals[x]=-np.inf
    return int(vals.argmax()),float(weights[0])


def cond(m,x,value):
    v=m.cov[x]/m.var[x]
    return m.mean+v*(value-m.mean[x]),np.maximum(1.e-18,m.var-v*m.cov[x])
