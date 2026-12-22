"""Two opportunities to improve an observed feasible design. Same reward units throughout."""
from functools import lru_cache
import numpy as np
from scipy.special import ndtr,ndtri,expit,roots_hermitenorm
from scipy.stats import qmc


def gain(mu,sd,limit,best):
    """E[1(J<=limit) * min(best, (best-J)+)] for normal J. Cold start uses PoF."""
    sd=np.maximum(sd,1.e-12)
    if best is None:
        return ndtr((limit-mu)/sd)
    def part(level):
        z=(np.minimum(limit,level)-mu)/sd
        return (level-mu)*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    return np.clip(part(best)-part(0.),0.,best)


def forecast(law):
    W=law.work
    R=law.loss
    ok=np.ones(len(R.mean))
    for gate in law.gate:
        ok*=ndtr(-gate.mean/np.sqrt(gate.var))
    each=np.array([gain(m.mean+R.mean,np.sqrt(m.var+R.var),law.cap,law.best)*ok for m in W])
    return law.prob@each,each


def bayes(p,measurement,mean,var):
    """First axis carries the two competing W covariance structures."""
    ll=-.5*(np.log(var)+(measurement-mean)**2/var)
    with np.errstate(divide='ignore'):
        ratio=np.log(p[0])-np.log(p[1])+ll[0]-ll[1]
    return np.array([expit(ratio),expit(-ratio)])


def entropy(p):
    return -np.sum(p*np.log(np.maximum(1.e-300,p)),axis=0)


@lru_cache(maxsize=128)
def nodes(seed,power,order,dim):
    u=qmc.Sobol(dim,scramble=True,seed=seed).random_base2(power)
    z=ndtri(np.clip(u,1.e-12,1.-1.e-12)).T
    x,w=roots_hermitenorm(order)
    return z,x,w/w.sum()


def at(law,x,Y,seed,power=4,order=7):
    """One first action and all allowed second actions. Current observations are integrated out.

    For each first result F, estimate E[max m(F,W)-m_{y_F}(F,W)] directly.
    This is nonnegative even at low inner quadrature order. No entropy coefficient.
    """
    Y=np.asarray(Y,dtype=int)
    if x in Y or not len(Y):
        raise ValueError('First action and remaining actions must be disjoint')
    W,R,prob,gates,limit,best,_=law
    z,gh,gw=nodes(seed,power,order,1+len(gates))
    n=z.shape[1]
    # Sample the first ordinary report F=(J, auxiliary gates), stratifying the regime.
    M=np.array([w.mean for w in W])
    V=np.array([w.var for w in W])
    C=np.array([w.cov[x,Y] for w in W])
    mv=M[:,x,None]
    vv=V[:,x,None]
    mj=mv+R.mean[x]
    vj=vv+R.var[x]
    j=(mj+np.sqrt(vj)*z[0]).ravel()
    weights=np.repeat(prob/n,n)
    ph=bayes(prob[:,None],j,mj,vj)
    ok=j<=limit[x]
    survive=np.ones((len(j),len(Y)))
    for g,eps in zip(gates,z[1:],strict=True):
        t=np.tile(eps,2)
        ok&=g.mean[x]+np.sqrt(g.var[x])*t<=0.
        vec=g.cov[x,Y]/np.sqrt(g.var[x])
        sd=np.sqrt(np.maximum(g.var[Y]-vec**2,1.e-20))
        survive*=ndtr(-(g.mean[Y]+t[:,None]*vec)/sd)
    if best is None:
        first=ok.astype(float)
        survive[ok]=0.
        threshold=None
    else:
        first=ok*np.clip(best-j,0,best)
        threshold=(best-first)[:,None]
    # Conditional on F, using the entire current history, no W observation yet.
    cross=C+R.cov[x,Y]
    mbase=M[:,None,Y]+R.mean[Y]+((j-mj)/vj)[:,:,None]*cross[:,None,:]
    vbase=V[:,Y]+R.var[Y]-cross**2/vj
    blind=survive*gain(mbase,np.sqrt(np.maximum(vbase[:,None,:],0.)),limit[Y],threshold)
    avg=np.sum(ph[:,:,None]*blind,axis=0)
    y0=np.argmax(avg,axis=1)
    baseline=np.max(avg,axis=1)
    clair=np.sum(ph*blind.max(axis=2),axis=0)
    # Conditional innovation of W given J. Its slope is the difference of two kriging weights.
    center=mv+vv/vj*(j-mj)
    spread=np.sqrt(vv*R.var[x]/vj)
    slope=C/vv-R.cov[x,Y]/R.var[x]
    condvar=np.maximum(vbase-(slope*spread)**2,0.)
    work=(center[:,:,None]+spread[:,:,None]*gh).transpose(1,0,2).reshape(len(j),-1)
    inner=(ph[:,:,None]*gw).transpose(1,0,2).reshape(len(j),-1)
    post=bayes(ph[:,:,None],work,center[:,:,None],spread[:,:,None]**2)
    # W acts through reclassification and through local response learning.
    full=np.zeros((*work.shape,len(Y)))
    reveal=np.zeros_like(full)
    omniscient=np.zeros(work.shape)
    for h in range(2):
        m=mbase[h,:,None,:]+(work-center[h,:,None])[:,:,None]*slope[h]
        val=survive[:,None,:]*gain(m,np.sqrt(condvar[h]),limit[Y],
                                   None if best is None else threshold[:,None,:])
        full+=post[h,:,:,None]*val
        reveal+=post[h,:,:,None]*blind[h,:,None,:]
        omniscient+=post[h]*val.max(axis=2)
    def integrate(a):
        return float(weights@np.sum(inner*a,axis=1))
    def switch_value(vals):
        keep=np.take_along_axis(vals,y0[:,None,None],axis=2)[...,0]
        return integrate(vals.max(axis=2)-keep)
    base=float(weights@(first+baseline))
    option=switch_value(full)
    # Signed decomposition in expectation. See METHOD for finite quadrature discrepancy.
    before=float(weights@(clair-baseline))
    after=integrate(omniscient-full.max(axis=2))
    local=integrate(omniscient)-float(weights@clair)
    return dict(ordinary=base,full=base+option,option=option,
                regime_only=base+switch_value(reveal),before=before,after=after,within=local,
                changed=integrate((full.argmax(axis=2)!=y0[:,None]).astype(float)),
                classification=integrate(entropy(ph)[:,None]-entropy(post)),
                drift=option-(before-after+local),first=float(weights@first))


def shortlist(law,count):
    """Available to every lookahead comparator, including the ordinary-report policy."""
    a,c=forecast(law)
    n=len(a)
    if count>=n:
        return np.arange(n)
    diff=np.abs(law.work[0].mean-law.work[1].mean)
    scale=np.sqrt(law.work[0].var+law.work[1].var)
    ranks=[np.argsort(-v,kind='stable') for v in (a,a,c[0],c[1],diff/scale,scale)]
    indices=[]
    for r in zip(*ranks):
        for i in r:
            if i not in indices:
                indices.append(i)
                if len(indices)==count:
                    return np.array(indices)
    raise AssertionError


def evaluate(law,seed,count=12,power=4,order=7):
    ind=shortlist(law,count)
    return {int(i):at(law,i,np.delete(np.arange(len(law.labels)),i),seed,power,order) for i in ind}
