"""V13-B: conditional physical trends on the C10 search domain, V12 kernels.

At observed designs remove the physical mean using the *observed* parent.
At predictions feed the same sampled mass through the flight integral, and
the same sampled energy through consumption and reserve. Residual covariance
features stay fixed at the nominal design for a positive semidefinite kernel.
"""
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import qmc
from types import SimpleNamespace
from aacbo import Config
from aacbo.search import acquisition, select
from research_v12 import ports
from .model import build,audit,c

MODES={'Linked':'Port','LinkedAll':'All','LinkedTied':'Tied','LinkedPair':'Pair','Flat':'Port'}
KEYS=('airframe','terminal','depletion','voltage_proxy')

def energy_mean(x,m):
    # Memory-linear counterpart of the V12 prior mean at one or many masses.
    S,ar,t,e,w,v,climb=(x[k].to_numpy(float)[:,None] for k in
                           'area ar taper eta twist speed climb'.split())
    d=(v/64.5)**2*S/39
    z=m/5100/d
    induced=z*m/5100*10/ar*(21+.15*(w+3.5)**2+.16*(ar-10)+.55*(t-.75)-e*(1-t))
    dv=v-64.5
    other=d*(37.56-.053*dv+3.18*z-.6*(S-39)+.094*(ar-10))
    frac=750*(np.sqrt((v/climb)**2-1)+np.sqrt((v/1.5)**2-1))/102000
    den=np.exp(-np.linspace(0,750,5)/10100)
    integ=sum(k*r*(4.8+58*(z/r-.96)**2) for r,k in zip(den,(1,4,2,4,1)))
    flight=d*(frac*integ/12+(1-frac)*den[-1]*(4.8+58*(z/den[-1]-.96)**2))
    return 1.07*(induced+other+flight)+2.10-.137*dv+.148*z+.057*(climb-3)

def discharge(x,j):
    return (x.branch.eq('lfp').to_numpy()[:,None]*1.4*200/
            x.parallel.to_numpy()[:,None]*(j/75)**2)

def priors(x):
    mu,K,pack,C,V,pair=ports.priors(x)
    scale=V/468.
    mu[3]*=scale
    K[3]*=np.outer(scale,scale)
    return mu,K,pack,C,V

class Posterior:
    def __init__(self,g,hist,draws,seed):
        self.graph=g
        self.arm=g.arm
        self.rows=[r for r in hist if r['status']=='complete']
        self.tp=[r['design'] for r in self.rows]
        n=len(self.rows)
        train=pd.DataFrame(self.tp)
        mu,K,pack,C,V=priors(train)
        mass=np.array([r['airframe'] for r in self.rows])
        j=np.array([r['objective'] for r in self.rows])
        q=C*np.array([.35+r['constraints']['reserve'] for r in self.rows])-j
        u=V*np.array([1+r['constraints']['throttle'] for r in self.rows])
        if self.arm!='Flat':
            mu[1]=energy_mean(train,(mass+pack)[:,None]).ravel()
            mu[2]=discharge(train,j[:,None]).ravel()
        self.delta=np.stack([mass,j,q,u])-mu
        self.ids=np.arange(n)
        L=np.linalg.cholesky(K)
        z=np.linalg.solve(L,self.delta[:,None,:,None])[...,0]
        ll=-.5*np.sum(z*z,axis=-1)-np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)
        self.w=ports.routing(ll,MODES[self.arm])
        self.models={}
        for k,name in enumerate(KEYS):
            info={p:dict(log_evidence=float(l),weight=float(w))
                  for p,l,w in zip(ports.PARTS,ll[k],self.w[k])}
            self.models[name]=SimpleNamespace(audit=(),structure=info,
                      rho=None,components=(None,)*4,weights=self.w[k])
        if draws<2 or draws&(draws-1):raise ValueError('power of 2 required')
        u=qmc.Sobol(8,scramble=True,seed=seed).random_base2(int(np.log2(draws)))
        self.z=ndtri(np.clip(u[:,:4].T,1e-14,1-1e-14))
        self.choice=[np.searchsorted(w.cumsum()[:-1],u[:,4+(0 if self.arm=='LinkedTied' else i)],
                                    side='right') for i,w in enumerate(self.w)]

    def sample(self,points):
        n=len(self.rows)
        x=pd.DataFrame(self.tp+points)
        mu,K,pack,C,V=priors(x)
        test=np.arange(n,len(x))
        _,a,b=ports.fit(np.zeros_like(mu),K,self.delta,self.ids,test)
        eps=[a[i,ids].T+b[i,ids].T*self.z[i] for i,ids in enumerate(self.choice)]
        m=mu[0,n:,None]+eps[0]+pack[n:,None]
        j=(mu[1,n:,None] if self.arm=='Flat' else energy_mean(x.iloc[n:],m))+eps[1]
        q=(mu[2,n:,None] if self.arm=='Flat' else discharge(x.iloc[n:],j))+eps[2]
        # u encodes the two-sided throttle margin. It is not a measured voltage.
        u=(mu[3,n:,None]+eps[3])/V[n:,None]
        data=dict(mass=m,terminal=j,depletion=q,overweight=m-5670.,
                  reserve=(j+q)/C[n:,None]-.35,throttle=u-1.)
        if not all(np.isfinite(y).all() for y in data.values()):raise ArithmeticError('nonfinite sample')
        return data

    def local_weights(self,design):
        return {}

def prepare(arm,rows):
    g,h,best=build('Equal',rows)
    class Linked:
        objective=g.objective
        constraints=g.constraints
        space=g.space
        def fit(self,hist,draws,seed):
            self.last=Posterior(self,hist,draws,seed)
            return self.last
    model=Linked()
    model.arm=arm
    return model,h,best

def choose(arm,rows,points,seed,draws=128):
    g,h,best=prepare(arm,rows)
    score=acquisition(g,g.fit(h,draws,seed+len(rows)),points,h,best)
    j=int(np.lexsort(score.T[::-1])[-1])
    return j,audit(g,points[j],rows,best,score[j,0])

def propose(arm,rows,seed,*,draws=128,candidates=512,budget=48):
    if arm not in MODES or len(rows)<12 or len(rows)>=budget:raise ValueError(arm)
    g,h,best=prepare(arm,rows)
    cfg=Config(seed=seed,initial=12,budget=budget,draws=draws,candidates=candidates,refine=2)
    x,d=select(g,h,best,cfg)
    d.update(audit(g,x,rows,best,d['score']))
    if x in [r['design'] for r in rows]:raise RuntimeError('Revisit')
    c.job(x,'validation')
    return x,d
