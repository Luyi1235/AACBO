"""Smallest aircraft candidate. No fitting of a transfer coefficient or task matrix."""
import numpy as np
from scipy.linalg import solve_triangular
from aacbo.effects import EffectGP
from aacbo.gp import matern
from aacbo.search import usability
from .bridge import graph, project
from .margin import press
from .policy import forward


class PhysicalGP:
    """Physical readout shared only when its target-branch PRESS decreases."""
    def __init__(self,pooled,w,j,branch):
        t=pooled.labels==branch
        if not t.any():
            raise ValueError('Initialize both branches with complete histories')
        local=EffectGP(pooled.spec,pooled.x[t],pooled.labels[t],j[t],matern)
        self.local=local
        self.pooled=pooled
        a,b=press(local.L,w[t]),press(pooled.L,w)[t]
        self.error=(float(a@a),float(b@b))
        self.share=bool(t.sum()>=2 and self.error[1]<self.error[0])
        if self.share:
            # Share the conditional mean, retain the recipient scale.
            self.w=project(pooled.L,w)._replace(scale2=project(local.L,w[t]).scale2)
            self.y=project(local.L,j[t]-w[t])
        else:
            self.y=project(local.L,j[t])

    def predict(self,x):
        def predict(g,f):
            k=g.kernel(g.x,x,True)
            a=solve_triangular(g.L,k,lower=True)
            v=g.kernel(x,x,True,paired=True)-np.sum(a*a,axis=0)
            return f.alpha@k,f.scale2*np.maximum(0.,v)
        m,v=predict(self.local,self.y)
        if self.share:
            u,r=predict(self.pooled,self.w)
            m,v=m+u,v+r
        # The common forward adapter expects two endpoints. They coincide here.
        pred=m,np.sqrt(v)
        return pred,pred


def propose(rows,points,mission,seed):
    """One finite-pool action. rows include work on successes; points are designs only."""
    if not points:
        raise ValueError('Empty candidate set')
    post,best=graph(rows,mission,'S1',128,seed)
    p,dist=usability(post.graph.space,points,rows)
    pooled,=post.models['terminal'].components
    valid=[r for r in rows if r['status']=='complete']
    w,j=(np.array([r[k] for r in valid],dtype=float) for k in ('work','objective'))
    if not np.isfinite(w).all() or not np.isfinite(j).all():
        raise ValueError('Need work and energy from each completed design')
    scores=np.full(len(points),np.nan)
    diagnostic={}
    for b in post.graph.space.branches:
        ids=[i for i,x in enumerate(points) if x['branch']==b]
        if not ids:
            continue
        model=PhysicalGP(pooled,w,j,b)
        diagnostic[b]=dict(share=model.share,press_local=model.error[0],press_shared=model.error[1])
        for k in range(0,len(ids),64):
            idx=ids[k:k+64]
            y=forward(post,[points[i] for i in idx],model,best,'Work')[0][0]
            scores[idx]=p[idx]*y.mean(axis=1)
    if not np.isfinite(scores).all():
        raise ValueError('Unscored candidate or nonfinite utility')
    return int(np.lexsort((dist,scores))[-1]),diagnostic
