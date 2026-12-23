"""C10 physical graph with architecture-partition mixtures for each learned response.

The original design space, measured parents, shared trends, GP scales, constraints
and acquisition code are imported, not refitted on an archive. A node may pool
its residual by wing, cell, their pair, or across the full space.
"""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from scipy.special import softmax
from aacbo import Config, Graph, Effects
from aacbo.gp import matern
from aacbo.graph import Posterior
from aacbo.effects import EffectGP
from aacbo.search import select, acquisition
from experiment_c_20261218 import c4_problem as c
from research_v2.policy import prepare as original, forecast
from research_v2.benchmark import adapted

PARTS = ('all', 'wing', 'cell', 'pair')
PORTS = ('airframe','terminal','soc_delta','throttle')
ARMS = ('V13','Equal','All','Tied','Pair','MixedBO','GA','Random')
# Equal is the original C10 two-way fixed mixture; All/Tied/Pair use the full graph.
DRAW_COUNT = 128

def groups(x):
    w = 0 if x['taper']==1. else 1 if x['eta']==0. else 2
    b = int(x['branch']=='lfp')
    return (0,w,b,2*w+b)

class Node:
    audit=()
    rho=None

    def __init__(self, spec, X, labels, y):
        self.spec = spec
        if spec.name=='terminal':
            # Identical prior on the shared C10 feature trend, residual pooled by partition.
            e = replace(spec.effects.options[0], residual_share=0.)
        else:
            zeros = (0.,)*(1+len(spec.parents))
            e = Effects(zeros,zeros,(1.,)*len(zeros),0.)
        gp = replace(spec, rho='effects', effects=e)
        self.components = [EffectGP(gp,X,g,y,matern) for g in labels.T]
        self.ll = np.array([m.log_evidence for m in self.components])
        if not np.isfinite(self.ll).all():
            raise ArithmeticError('Invalid evidence')

    def route(self, w):
        self.weights = np.asarray(w,dtype=float)
        self.structure = {name:dict(log_evidence=float(l),weight=float(p))
                          for name,l,p in zip(PARTS,self.ll,w)}
    def assignments(self, uniforms):
        return np.searchsorted(self.weights.cumsum()[:-1],uniforms,side='right')

class Joint(Posterior):
    """Pointwise Sobol draws. A child sees the same parent draw as the objective."""
    def sample(self, points):
        values = [self.graph.space.canonical(p) for p in points]
        branch = values[0]['branch']
        if any(p['branch']!=branch for p in values):
            raise ValueError('Mixed branch batch')
        x = {k:np.asarray([p[k] for p in values],float)[:,None] for k in values[0] if k!='branch'}
        labels = np.asarray([groups(p) for p in values])
        for node in self.graph.paths[branch]:
            name = node.name
            args = [x[k] for k in node.parents]
            if name not in self.models:
                v = np.broadcast_to(np.asarray(node.fn(*args),float),
                                    (len(values),max(a.shape[1] for a in args)))
            else:
                # Partition labels select shared training rows, never the unseen response.
                m = self.models[name]
                z = np.stack(np.broadcast_arrays(*args),axis=-1)
                v = np.empty((len(values),self.draws))
                for j in np.unique(self.choice[name]):
                    cols = np.flatnonzero(self.choice[name]==j)
                    for group in np.unique(labels[:,j]):
                        idx = np.flatnonzero(labels[:,j]==group)
                        q = z[idx] if z.shape[1]==1 else z[np.ix_(idx,cols)]
                        mean,sd,_ = m.components[j].project(q.reshape(-1,q.shape[-1]),group)
                        v[np.ix_(idx,cols)] = (mean.reshape(q.shape[:2])
                                                + sd.reshape(q.shape[:2])*self.z[name][cols])
            if not np.isfinite(v).all():
                raise ArithmeticError('Nonfinite response '+name)
            x[name] = v
        return {k:np.broadcast_to(v,(len(points),self.draws)) for k,v in x.items()}

    def contrast(self,*args,**kwargs):
        raise NotImplementedError('Only pointwise acquisition uses this posterior')

class PhysicalGraph(Graph):
    def __init__(self, base, arm):
        super().__init__(base.space,base.paths,base.objective,base.constraints)
        if set(self.specs)!=set(PORTS):
            raise ValueError('Physical graph mismatch')
        self.arm = arm

    def fit(self,history,draws,seed):
        paid = [r for r in history if r['status']=='complete']
        labels = np.asarray([groups(r['design']) for r in paid])
        obs = [self.observed(r['design'],r['values']) for r in paid]
        nodes={}
        for name,spec in self.specs.items():
            X = np.array([[v[k] for k in spec.parents] for v in obs])
            y = np.array([v[name] for v in obs])
            nodes[name]=Node(spec,X,labels,y)
        joint = softmax(sum(m.ll for m in nodes.values()))
        for name,m in nodes.items():
            if self.arm=='Tied':
                w=joint
            elif self.arm=='V13':
                w=softmax(m.ll)
            elif self.arm in ('All','Pair'):
                w=np.eye(4)[PARTS.index(self.arm.lower())]
            else:
                raise ValueError(self.arm)
            m.route(w)
        post=Joint(self,nodes,draws,seed)
        if self.arm=='Tied':
            # One latent partition per full draw, not four independent samples.
            post.choice={k:post.choice['terminal'] for k in nodes}
        self.last=post
        return post

def build(arm, rows, mission=None):
    if arm not in ARMS or arm in ('GA','Random'):
        raise ValueError(arm)
    if sum(r['status']=='complete' for r in rows)<4:
        raise ValueError('Insufficient valid observations')
    code = 'MixedBO' if arm=='MixedBO' else 'M0'
    g,hist,best = (original(code,rows) if mission is None else adapted(code,rows,*mission))
    if arm not in ('MixedBO','Equal'):
        g=PhysicalGraph(g,arm)
    for row in hist:
        if row['values']:
            x=g.observed(row['design'],row['values'])
            if any(abs(x[k]-row['constraints'][k])>1e-6 for k in c.LIMITS):
                raise ValueError('Graph did not reconstruct a constraint')
    return g,hist,best

def audit(g,x,rows,best,score):
    post=g.last
    fc=forecast(post,x,rows,best)
    if not np.isclose(fc['utility']*fc['usability'],score,rtol=1e-8,atol=1e-9):
        raise ArithmeticError('Forecast differs from ranking')
    return dict(score=float(score),forecast=fc,weights={k:m.weights.tolist()
                 for k,m in post.models.items() if len(m.components)>1})

def choose(arm,rows,points,seed,draws=DRAW_COUNT):
    """Fixed-menu diagnostic. points contains inputs only."""
    if not points: raise ValueError('empty menu')
    if arm=='Random':
        j=int(np.random.default_rng([seed,len(rows)]).integers(len(points)))
        return j,{}
    g,h,best=build(arm,rows)
    post=g.fit(h,draws,seed+len(rows))
    score=acquisition(g,post,points,h,best)
    j=int(np.lexsort(score.T[::-1])[-1])
    return j,audit(g,points[j],rows,best,score[j,0])

def propose(arm,rows,seed,mission=None,*,draws=DRAW_COUNT,candidates=512,budget=48):
    """One fresh proposal in the C10 nine-variable domain. No stored candidate menu."""
    if arm not in ARMS or len(rows)<12 or len(rows)>=budget:
        raise ValueError((arm,len(rows),budget))
    if arm in ('Random','GA') or sum(r['status']=='complete' for r in rows)<4:
        method=arm if arm in ('GA','Random') else 'Random'
        with patch.object(c,'SEED',seed):
            x=c.heuristic(method,rows)
        detail=dict(phase=method if arm==method else 'recovery')
    else:
        g,h,best=build(arm,rows,mission)
        cfg=Config(seed=seed,initial=12,budget=budget,draws=draws,candidates=candidates,refine=2)
        x,detail=select(g,h,best,cfg)
        detail.update(audit(g,x,rows,best,detail['score']))
        if mission is not None:
            # Synthetic stress tests use a different reserve convention.
            detail['forecast'].pop('pred_soc',None)
    if x in [r['design'] for r in rows]:
        raise RuntimeError('Revisit')
    c.job(x,'validation')
    return x,detail
