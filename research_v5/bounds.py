"""Enclose the value of a final scalar channel at fixed ordinary quadrature nodes.

Adaptive subdivision refines only first actions that could still win. Exact normal
probability mass in each bin. The two infinite tails are paid at the payoff bound.
"""
from pathlib import Path
import sys,json,zipfile
import numpy as np
from scipy.special import ndtr
from .flight_operator import law
from .field import families
from .operator import outer,inner
from .value import gain
from research_v2.flight import C10
from research_v2.report import export


class Envelope:
    def __init__(self,e,i,k=48,l=15):
        n=e.n
        Y=np.delete(np.arange(n),i)
        sel=e.indices(i,2)
        A=np.linalg.solve(np.linalg.cholesky(e.cov[np.ix_(sel,sel)]),e.cov[sel,:n]).T
        z,w=outer(e.mean[i],A[i,0],e.best,e.cap[i],k)
        t,p=inner(1,l)
        j=e.mean[i]+A[i,0]*z
        first=(j<=e.cap[i])*np.clip(e.best-j,0.,e.best)
        self.b=np.repeat(e.best-first,l)
        self.weight=(w[:,None]*p).ravel()
        self.cap=e.cap[Y]
        self.mu=e.mean[Y]+np.repeat(z,l)[:,None]*A[Y,0]+np.tile(t.ravel(),len(z))[:,None]*A[Y,1]
        self.c=A[Y,2]
        self.sd=np.sqrt(np.maximum(e.cov.diagonal()[Y]-np.sum(A[Y]**2,axis=1),0.))
        avg=gain(self.mu,np.sqrt(self.sd**2+self.c**2),self.cap,self.b[:,None])
        self.ref=avg.argmax(axis=1)
        self.base=float(w@first+self.weight@avg.max(axis=1))

    def endpoints(self,z):
        return gain(self.mu+z*self.c,self.sd,self.cap,self.b[:,None])

    def interval(self,n,tail=7.):
        # Bound the extra value directly. If no challenger can win a bin,
        # its contribution to the interval width is exactly zero.
        left=self.endpoints(-tail)
        low=0.
        high=2*ndtr(-tail)*(self.weight@self.b)
        ii=np.arange(len(self.b))
        left_z=-tail
        for z in np.linspace(-tail,tail,n+1)[1:]:
            right=self.endpoints(z)
            down,up=np.minimum(left,right),np.maximum(left,right)
            lo,hi=down[ii,self.ref].copy(),up[ii,self.ref].copy()
            down[ii,self.ref]=up[ii,self.ref]=-np.inf
            prob=ndtr(z)-ndtr(left_z)
            lower=np.maximum(0.,down.max(axis=1)-hi)
            upper=np.maximum(0.,up.max(axis=1)-lo)
            low+=prob*(self.weight@lower)
            high+=prob*(self.weight@upper)
            left,left_z=right,z
        return self.base+low,self.base+high


def enclose(e,limit=2048,verbose=False):
    active=list(range(e.n))
    out={}
    n=4
    while n<=limit:
        for i in active:
            q=Envelope(e,i)
            low,high=q.interval(n)
            if i in out:
                low=max(low,out[i]['lower'])
                high=min(high,out[i]['upper'])
            assert high>=low-1.e-9
            out[i]=dict(x=i,bins=n,base=q.base,lower=low,upper=high)
        bound=max(d['lower'] for d in out.values())
        active=[i for i in active if out[i]['upper']+1.e-10>=bound]
        if verbose:
            print(n,len(active),sorted(active)[:4],bound,flush=True)
        if len(active)==1:
            break
        n*=2
    return [dict(v,possible=int(i in active)) for i,v in out.items()]


if __name__=='__main__':
    pool=[o for _,_,v in families() for _,_,o in v]
    rows=[]
    for s in (716000,720000):
        with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
            hist=[json.loads(z.read(f'seed_{s}/init_{i:02d}.json')) for i in range(1,13)]
        pts=[r['row']['design'] for r in pool if r['row']['design'] not in [a['row']['design'] for a in hist]]
        e,_=law(hist,pts)
        rows+=[dict(seed=s,**v) for v in enclose(e,verbose=True)]
    export(Path(sys.argv[1]),'bounds',rows)
