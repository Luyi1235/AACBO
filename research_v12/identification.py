"""Decisions robust to observationally indistinguishable architecture partitions."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .ports import priors,forecast,routing,ARMS
from .replay import main

def equivalence(pair,ids):
    """Relation equality on the training set, independent of labels and kernel scales."""
    a=pair[np.asarray(ids,dtype=int)]
    groups={}
    for j,f in enumerate((np.zeros_like(a),a//2,a%2,a)):
        signature=np.equal.outer(f,f).tobytes()
        groups.setdefault(signature,[]).append(j)
    return tuple(groups.values())

def vertices(w,groups):
    out=[]
    for indices in product(*groups):
        v=np.zeros_like(w)
        for j,g in zip(indices,groups):
            v[j]=w[g].sum()
        out.append(v)
    return np.array(out)

def bounds(state,groups):
    ll,_,(pm,pu),_,g=state
    mass,energy,charge,volt=[vertices(k,groups) for k in routing(ll,'Port')]
    S=np.einsum('ai,bj,ck,dl,in,jkn,ln->abcdn',mass,energy,charge,volt,pm,g,pu,optimize=True)
    S=S.reshape(-1,S.shape[-1])
    regret=(S.max(axis=1,keepdims=True)-S).max(axis=0)
    return S,regret

class Experiment:
    arms=(*ARMS,'Robust')
    def __init__(self,norm):
        self.norm=norm
        self.lines=[]
    def base(self,x):
        p=priors(x)
        if self.norm:
            scale=p[4]/468.
            p[0][3]*=scale
            p[1][3]*=np.outer(scale,scale)
        return p
    def choose(self,state,strategy,base,history,pending,args):
        if strategy!='Robust':return forecast(state,strategy)
        mean,pf,score,w=forecast(state,'Port')
        ids=history.index[history.status=='complete']
        groups=equivalence(base[-1],ids)
        S,r=bounds(state,groups)
        i=int(score.argmax())
        # Same-index tie break as the nominal method after favoring nominal EI.
        j=int(np.lexsort((np.arange(len(score)),-score,r))[0])
        assert np.all(score<=S.max(axis=0)+1.e-10) and np.all(score>=S.min(axis=0)-1.e-10)
        self.lines.append(dict(**args,groups=len(groups),vertices=len(S),nominal=pending[i]+1,
                robust=pending[j]+1,nominal_r=r[i],minimum_r=r[j],possible=len(set(S.argmax(1))),
                certain=int(r[j]<1.e-9),same=int(i==j),nominal_score=score[i],robust_score=score[j]))
        # Cumulative log records negative worst regret as acquisition score.
        # Keep the lexicographic tie break explicit for equal regrets.
        action=-r
        if np.argmax(action)!=j:action[j]=np.nextafter(action[j],np.inf)
        return mean,pf,action,w
if __name__=='__main__':
    exp=Experiment(bool(int(sys.argv[2])))
    target=Path(sys.argv[1])
    main(target,int(sys.argv[3]) if len(sys.argv)>3 else 32,exp)
    pd.DataFrame(exp.lines).to_csv(target/'bounds.csv',index=False)
