"""A dimensionless, known-law test. It grants no target values to the policies."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from .operator import Experiment,action,score,condition,contrasts
from .value import gain
from research_v2.report import export


def make(seed,mode):
    """Four families. Three operating points per family. All outputs in normalized cost units."""
    rng=np.random.default_rng(seed)
    family=np.repeat(np.arange(4),3)
    n=len(family)
    same=family[:,None]==family
    t=np.tile([-1.,0.,1.],4)
    # A shared, uncertain load law plus a known penalty for extreme settings.
    intercept=np.repeat(rng.uniform(9.,11.,4),3)
    slope=np.repeat(rng.normal(0.,.6,4),3)
    cost=intercept+t*slope+.4*t*t
    cap=rng.uniform(8.,13.,n)
    amplitude=np.repeat(rng.uniform(.6,1.4,4),3)
    sigma=np.repeat(rng.uniform(.6,1.4,4),3)
    G=np.outer(amplitude,amplitude)*same
    S=np.outer(sigma,sigma)*same
    # 3 matched pairs per trace. Difference amplitude changes with the queried operating point.
    d=rng.uniform(.025,1.,(n,3))
    error=.25*np.sqrt(2.)/np.linalg.norm(d,axis=1)
    if mode=='weak':
        error*=20
    if mode=='null':
        S=np.zeros_like(S)
    if mode not in ('nominal','weak','null'):
        raise ValueError(mode)
    K=G+t[:,None]*S*t+.05**2*np.eye(n)
    cross=t[:,None]*S
    joint=np.block([[K,cross],[cross.T,S+np.diag(error**2)]])
    return Experiment(np.r_[cost,slope],joint,cap,11.),error


def performance(e,x,use,seed,n=2048):
    """Independent first-outcome samples. Integrate the second payoff analytically."""
    from scipy.stats import qmc
    from scipy.special import ndtri
    i=e.indices(x,int(use))
    L=np.linalg.cholesky(e.cov[np.ix_(i,i)])
    A=np.linalg.solve(L,e.cov[i,:e.n]).T
    z=ndtri(qmc.Sobol(2,seed=seed,scramble=True).random_base2(int(np.log2(n))))[:,:len(i)]
    m=e.mean[:e.n]+z@A.T
    j=m[:,x]
    b=np.where(j<=e.cap[x],np.clip(j,0.,e.best),e.best)
    sd=np.sqrt(np.maximum(0.,e.cov.diagonal()[:e.n]-np.sum(A*A,axis=1)))
    vals=gain(m,sd,e.cap,b[:,None])
    vals[:,x]=-np.inf
    return float(np.mean(e.best-b+vals.max(axis=1)))


def run(job):
    s,mode=job
    e,error=make(s,mode)
    moves,tab=action(e,k=20,l=17)
    moves['identify']=int((e.cov.diagonal()[e.n:]/error**2).argmax())
    # Refine selected actions and also evaluate every candidate by independent integration.
    yes=np.array([performance(e,i,True,s+11) for i in range(e.n)])
    no=np.array([performance(e,i,False,s+11) for i in range(e.n)])
    out=[]
    for i,d in enumerate(tab):
        out.append(dict(seed=s,mode=mode,x=i,**d,read=yes[i],hidden=no[i],
                        **{'pick_'+k:int(i==v) for k,v in moves.items()}))
    return out


if __name__=='__main__':
    jobs=[(i,m) for i in range(2071000,2071256) for m in ('nominal','weak','null')]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        out=[r for rows in pool.map(run,jobs) for r in rows]
    export(Path(sys.argv[1]),'controlled',out)
