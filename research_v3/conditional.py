"""One-model feasibility and improvement integral for the frozen C10 graph."""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from scipy.special import ndtr, ndtri

from aacbo import Known, Config, search
from research_v2.policy import PolicyGraph, forecast, prepare, propose


def cdf(upper,mu,sd):
    z=np.divide(upper-mu,sd,out=np.zeros(np.broadcast_shapes(np.shape(upper),mu.shape)),where=sd>0)
    return np.where(sd>0,ndtr(z),np.asarray(mu<=upper,dtype=float))


def restrict(mu,sd,z,upper):
    """Truncate one normal from above. Return the transformed samples and retained mass."""
    if upper is None:
        return mu+sd*z, np.ones_like(mu)
    p=cdf(upper,mu,sd)
    u=np.clip(ndtr(z)*p,np.nextafter(0.,1.),np.nextafter(1.,0.))
    return mu+sd*ndtri(u),p


def integral(post,points,best,*,upper_tail=False):
    """Return conditional improvement and joint probability for a single branch."""
    b=points[0]['branch']
    if any(x['branch']!=b for x in points):
        raise ValueError('Single branch required')
    g=post.graph
    assert set(g.specs)=={'airframe','terminal','soc_delta','throttle'}
    assert set(g.constraints)=={'overweight','throttle','reserve'}
    x={k:np.asarray([p[k] for p in points])[:,None] for k in points[0] if k!='branch'}
    weight=1.
    for node in g.paths[b]:
        name=node.name
        if name in ('overweight','reserve'):
            continue
        parents=[x[k] for k in node.parents]
        if isinstance(node,Known):
            x[name]=np.asarray(node.fn(*parents),dtype=float)
            continue
        features=np.stack(np.broadcast_arrays(*parents),axis=-1)
        model,=post.models[name].components
        m,s,_=model.project(features.reshape(-1,features.shape[-1]),b)
        mu,sd=m.reshape(features.shape[:2]),s.reshape(features.shape[:2])
        if name in ('airframe','terminal'):
            upper=5670.-x['pack'] if name=='airframe' else best
            if name=='terminal' and upper_tail:
                if best is None:
                    raise ValueError('Tail requires incumbent')
                neg,p=restrict(-mu,sd,-post.z[name],-best)
                x[name]=-neg
                p=1.-cdf(best,mu,sd)
            else:
                x[name],p=restrict(mu,sd,post.z[name],upper)
        else:
            upper=-x['usage'] if name=='soc_delta' else 0.
            p=cdf(upper,mu,sd)
        weight=weight*p
    gain=1. if best is None else np.maximum(best-x['terminal'],0.)
    return (gain*weight).mean(axis=1), weight.mean(axis=1)


def acquisition(g,post,points,hist,best):
    scores=np.empty(len(points))
    for b in g.space.branches:
        ids=[i for i,p in enumerate(points) if p['branch']==b]
        for j in range(0,len(ids),64):
            group=ids[j:j+64]
            scores[group]=integral(post,[points[i] for i in group],best)[0]
    usability,dist=search.usability(g.space,points,hist)
    if not np.isfinite(scores).all():
        raise ArithmeticError('Invalid integral')
    return np.column_stack((usability*scores,dist,dist))


def flat(g):
    node=g.specs['terminal']
    e,=node.effects.options
    e=replace(e,sd=(e.sd[0],)+(0.,)*(len(e.sd)-1))
    n=replace(node,effects=replace(node.effects,options=(e,)))
    return PolicyGraph(g,{b:[n if v.name=='terminal' else v for v in path]
                          for b,path in g.paths.items()},True)


def decide(method,rows,seed):
    if method not in ('Flat','C1'):
        raise ValueError(method)
    if sum(r['status']=='complete' for r in rows)<4:
        return propose('S1',rows,seed)
    g,h,best=prepare('S1',rows)
    cfg=Config(seed=seed,initial=12,budget=48,draws=128,candidates=512,refine=2)
    if method=='Flat':
        g=flat(g)
        x,d=search.select(g,h,best,cfg)
    else:
        with patch.object(search,'acquisition',acquisition):
            x,d=search.select(g,h,best,cfg)
    f=forecast(g.last,x,rows,best)
    if method=='C1':
        value,joint=integral(g.last,[x],best)
        tail=0. if best is None else integral(g.last,[x],best,upper_tail=True)[1][0]
        f.update(utility=float(value[0]),p_joint=None if best is None else float(joint[0]),
                 p_feasible=float(joint[0]+tail))
    assert abs(f['utility']*f['usability']-d['score'])<1.e-7
    d['forecast']=f
    return x,d
