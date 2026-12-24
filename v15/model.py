"""Evidence over architecture partition and unresolved variation per response.

The smooth kernel, physical trends, data and feasibility tests stay fixed.
The two noise levels model local discrepancies, not measured solver jitter.
"""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import qmc
from v13 import linked
from v14.decision import fit as baseline

def priors(frame):
    mu,K,pack,C,V=linked.priors(frame)
    # Diagonal terms of research_v12.ports, including the linked voltage scaling.
    S,A,v=(frame[k].to_numpy(float) for k in ('area','ar','speed'))
    D=(v/64.5)**2*S/39.
    I=((mu[0]+pack)/5100.)**2/D*10/A
    var=1.07**2*((.12*I)**2+.12**2+(.08*D)**2)+.07**2
    diagonal=np.array(np.broadcast_arrays(4.,var,.035**2,(2*V/468.)**2))
    smooth=K.copy()
    i=np.arange(len(frame))
    smooth[:,:,i,i]-=(1-.1**2)*diagonal[:,None,:]
    return mu,np.concatenate((K,smooth),axis=1),pack,C,V

def fit(rows,seed,mode='Adaptive',draws=128):
    graph,h,best,base=baseline(rows,seed,'Adaptive',draws)
    if mode=='FixedNoise':return graph,h,best,base
    # This view is used only by V14's conditional integral. No legacy sample()
    # or model metadata survive with incompatible component indices.
    p=SimpleNamespace(graph=graph,rows=base.rows,tp=base.tp,delta=base.delta,ids=base.ids,
                      z=base.z,conditional_prior=priors)
    _,K,_,_,_=priors(pd.DataFrame(p.tp))
    L=np.linalg.cholesky(K)
    z=np.linalg.solve(L,p.delta[:,None,:,None])[...,0]
    evidence=-.5*np.sum(z*z,axis=-1)-np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)
    if mode!='Adaptive':
        fixed={'Pair':[3]*4,'All':[0]*4,'State':[0,0,2,0]}[mode]
        allowed=np.arange(8)[None,:]%4==np.array(fixed)[:,None]
        evidence=np.where(allowed,evidence,-np.inf)
    # Equiprobable admissible hypotheses, joint draw of scale and partition.
    joint=softmax(evidence,axis=1)
    p.w=joint[:,:4]+joint[:,4:]
    p.smooth=joint[:,4:].sum(1)
    p.joint=joint
    u=qmc.Sobol(8,scramble=True,seed=seed).random_base2(int(np.log2(draws)))
    p.choice=[np.searchsorted(w.cumsum()[:-1],u[:,4+j],side='right') for j,w in enumerate(joint)]
    graph.last=p
    return graph,h,best,p
