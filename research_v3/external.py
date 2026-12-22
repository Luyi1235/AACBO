"""BoTorch mixed GP with exact independent-output log CEI on C10 legal candidates."""
from types import SimpleNamespace
from unittest.mock import patch
import math
import numpy as np
from scipy.special import ndtr

from aacbo import search, Config
from research_v2.policy import prepare, propose
from research_v2.flight import c


def encode(x):
    b=x['branch']
    levels=c.LEVELS[b]
    p=(x['parallel']-min(levels))/(max(levels)-min(levels))
    z=[(x[k]-a)/(hi-a) for k,(a,hi) in c.BOUNDS.items() if k!='eta']
    # Equal distance from the inactive state to every active state.
    phi=.5*np.pi*x['eta']/c.BOUNDS['eta'][1]
    active=float(x['taper']<1.)
    return [p,*z,active*math.cos(phi),active*math.sin(phi),float(b=='lfp')]


def decide(rows,seed):
    import torch
    from botorch.models.gp_regression_mixed import MixedSingleTaskGP
    from botorch.acquisition.analytic import LogConstrainedExpectedImprovement, LogProbabilityOfFeasibility
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood

    valid=[r for r in rows if r['status']=='complete']
    if len(valid)<4:
        return propose('MixedBO',rows,seed)
    torch.set_num_threads(1)
    torch.manual_seed(seed*100+len(rows))
    tensor=lambda a:torch.tensor(a,dtype=torch.double,device='cpu')
    def inputs(points):
        return tensor([encode(x) for x in points])
    x=inputs([r['design'] for r in valid])
    y=tensor([[r['objective']]+[r['constraints'][k] for k in ('reserve','overweight','throttle')]
              for r in valid])
    model=MixedSingleTaskGP(train_X=x,train_Y=y,cat_dims=[x.shape[1]-1])
    mll=ExactMarginalLogLikelihood(model.likelihood,model)
    fit_gpytorch_mll(mll)
    model.eval()
    g,h,best=prepare('MixedBO',rows)
    bounds={i:(None,0.) for i in (1,2,3)}
    if best is None:
        acq=LogProbabilityOfFeasibility(model=model,constraints=bounds)
    else:
        acq=LogConstrainedExpectedImprovement(model=model,best_f=tensor(best),objective_index=0,
                                              constraints=bounds,maximize=False)
    def score(graph,post,points,history,inc):
        p,dist=search.usability(graph.space,points,history)
        logval=acq(inputs(points).unsqueeze(1)).detach().numpy()
        if not np.isfinite(logval).all():
            raise ArithmeticError('Nonfinite log acquisition')
        return np.column_stack((logval+np.log(p),dist,dist))
    cfg=Config(seed=seed,initial=12,budget=48,draws=128,candidates=512,refine=2)
    # Only the legal point generator and the numerical usability term are reused.
    null=SimpleNamespace(models={},local_weights=lambda points:{})
    with torch.no_grad(), patch.object(g,'fit',return_value=null),patch.object(search,'acquisition',score):
        choice,d=search.select(g,h,best,cfg)
        sample=inputs([choice])
        posterior=model.posterior(sample)
        mu=posterior.mean[0].numpy()
        sd=posterior.variance[0].sqrt().numpy()
        log_utility=acq(sample.unsqueeze(1)).item()
    p=float(search.usability(g.space,[choice],h)[0][0])
    log_score=d.pop('score')
    assert abs(log_utility+math.log(p)-log_score)<1.e-6
    pf=float(ndtr(-mu[1:]/sd[1:]).prod())
    pj=None if best is None else float(pf*ndtr((best-mu[0])/sd[0]))
    d.update(log_score=log_score,score=math.exp(log_score),
             forecast=dict(pred_J=float(mu[0]),sd_J=float(sd[0]),pred_soc=.65-float(mu[1]),
                           sd_soc=float(sd[1]),p_feasible=pf,p_joint=pj,incumbent=best,
                           usability=p,utility=math.exp(log_utility)))
    return choice,d
