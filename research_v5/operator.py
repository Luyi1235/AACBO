"""A physical experiment is a linear observation operator, not a set of free labels."""
from typing import NamedTuple
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre,roots_hermitenorm
from .value import gain


class Experiment(NamedTuple):
    # Joint prior of terminal cost J, followed by columns of standardized sensors.
    mean: np.ndarray
    cov: np.ndarray
    cap: np.ndarray
    best: float

    @property
    def n(self):
        return len(self.cap)

    def indices(self,x,nextra):
        return x+np.arange(nextra+1)*self.n


def contrasts(A,N,y,noise):
    """N spans arbitrary nuisance effects. Return whitened informative contrasts."""
    A,N,y=map(np.asarray,(A,N,y))
    if noise<=0:
        raise ValueError('Need positive noise standard deviation')
    q,s,_=np.linalg.svd(N,full_matrices=True)
    basis=q[:,np.linalg.matrix_rank(N):]
    G=basis.T@A/noise
    if not G.size:
        return np.empty((0,A.shape[1])),np.empty(0)
    u,_,_=np.linalg.svd(G,full_matrices=False)
    P=u[:,:np.linalg.matrix_rank(G)].T
    return P@G,P@(basis.T@y/noise)


def condition(e,x,obs):
    """Update using just one paid measurement vector, never a sibling label."""
    i=e.indices(x,len(obs)-1)
    L=np.linalg.cholesky(e.cov[np.ix_(i,i)])
    A=np.linalg.solve(L,e.cov[i,:e.n]).T
    z=np.linalg.solve(L,np.array(obs)-e.mean[i])
    return e.mean[:e.n]+A@z,e.cov[:e.n,:e.n]-A@A.T


def next_action(e,x,obs):
    m,k=condition(e,x,obs)
    b=min(e.best,obs[0]) if obs[0]<=e.cap[x] else e.best
    score=gain(m,np.sqrt(np.maximum(0.,np.diag(k))),e.cap,max(0.,b))
    score[x]=-np.inf
    return int(score.argmax())


def block(e,x,nextra):
    """Residualize trace observations with respect to cost. Rotate into useful directions."""
    i=e.indices(x,nextra)
    L=np.linalg.cholesky(e.cov[np.ix_(i,i)])
    A=np.linalg.solve(L,e.cov[i,:e.n]).T
    base=A[:,0]
    D=A[:,1:].copy()
    D[x]=0.
    if nextra==0:
        return base,D
    u,s,_=np.linalg.svd(D,full_matrices=False)
    # Drop numerical roundoff, without a tuned variance-retention threshold.
    tol=np.finfo(float).eps*max(D.shape)*np.sqrt(e.cov.diagonal()[:e.n].max())
    keep=s>tol
    return base,u[:,keep]*s[keep]


@lru_cache(maxsize=16)
def rule(k):
    return roots_legendre(k)


def outer(mu,s,b,cap,k):
    """Stratify exactly at payoff discontinuities. The omitted tails are below 3e-19."""
    edges=np.unique(np.clip([-9.,-mu/s,(min(b,cap)-mu)/s,9.],-9.,9.))
    z,w=rule(k)
    scale=np.diff(edges)[:,None]/2
    t=edges[:-1,None]+scale*(z+1)
    return t.ravel(),(scale*w*np.exp(-.5*t*t)/np.sqrt(2*np.pi)).ravel()


@lru_cache(maxsize=16)
def inner(r,k):
    if r==0:
        return np.zeros((1,0)),np.ones(1)
    if r>2:
        raise ValueError('Reference solver supports up to two residual directions')
    z,w=roots_hermitenorm(k)
    w=w/w.sum()
    nodes=np.stack(np.meshgrid(*([z]*r),indexing='ij'),axis=-1)
    weights=np.prod(np.meshgrid(*([w]*r),indexing='ij'),axis=0)
    return nodes.reshape(-1,r),weights.ravel()


def score(e,x,nextra=1,k=20,l=9):
    """A two-opportunity rollout. Ordinary and augmented use the same past and same x."""
    I=np.flatnonzero(np.arange(e.n)!=x)
    m=e.mean[:e.n]
    v=e.cov.diagonal()[:e.n]
    z,w=outer(m[x],np.sqrt(v[x]),e.best,e.cap[x],k)
    j=m[x]+np.sqrt(v[x])*z
    first=(j<=e.cap[x])*np.clip(e.best-j,0,e.best)
    floor=e.best-first
    a,D=block(e,x,nextra)
    cond=m[I]+z[:,None]*a[I]
    vu=np.maximum(0.,v[I]-a[I]**2)
    q=gain(cond,np.sqrt(vu),e.cap[I],floor[:,None])
    ref=q.argmax(axis=1)
    static=(w@q).max()+w@first
    ordinary=w@(q.max(axis=1)+first)
    r=D.shape[1]
    Z,p=inner(r,l)
    B=D[I]
    var=np.maximum(0.,vu-np.sum(B**2,axis=1))
    mu=cond[:,None,:]+(Z@B.T)[None,:,:]
    val=gain(mu,np.sqrt(var),e.cap[I],floor[:,None,None])
    base=val[np.arange(len(w)),:,ref]
    delta=val.max(axis=2)-base
    option=float(w@delta@p)
    # Optional bound based on the Lipschitz constants of conditionally averaged payoffs.
    penalty=np.maximum(0.,floor[:,None]-np.maximum(e.cap[I],0.))
    lip=(1.+penalty/np.sqrt(np.maximum(2*np.pi*var,1.e-30)))*np.linalg.norm(B,axis=1)
    bound=float(w@(np.sqrt(2*r)*lip.max(axis=1)))
    return dict(rank=r,static=static,ordinary=ordinary,option=option,full=ordinary+option,
                drift=float(w@(base@p-q.max(axis=1))),bound=bound,
                switches=float(w@(val.argmax(axis=2)!=ref[:,None])@p))


def action(e,nextra=1,k=20,l=9):
    a=[score(e,i,nextra,k,l) for i in range(e.n)]
    ei=gain(e.mean[:e.n],np.sqrt(e.cov.diagonal()[:e.n]),e.cap,e.best)
    moves={key:int(np.argmax([v[key] for v in a])) for key in ('full','ordinary','option')}
    moves['greedy']=int(ei.argmax())
    return moves,a
