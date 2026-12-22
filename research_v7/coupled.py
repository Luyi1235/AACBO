"""Legal attachments change both the structure and the observation equation."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy.special import softmax
from .problems import instance


def sym(A):
    return .5*(A+np.swapaxes(A,-1,-2))


@dataclass(frozen=True)
class Assembly:
    # H is the known factor of the attachment stiffness B = H H.T.
    p: np.ndarray
    H: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self):
        n,d,k = self.H.shape
        if (self.p.shape != (d,) or self.lo.shape != (d,d) or self.hi.shape != (d,d)
                or not n or not k or not np.isfinite(self.H).all()
                or not np.isfinite(self.p).all() or np.linalg.norm(self.p)==0):
            raise ValueError('Invalid interface geometry')
        for a in (self.lo, self.hi-self.lo):
            if not np.isfinite(a).all() or not np.allclose(a,a.T,atol=1e-11,rtol=0):
                raise ValueError('Symmetric finite bounds required')
            np.linalg.cholesky(a)

    def start(self):
        return Posterior(self,self.lo.copy(),self.hi.copy(),(),(),())

    def inverse(self, K, ids):
        H = self.H[ids]
        return np.linalg.inv(K+H@H.transpose(0,2,1))


@dataclass(frozen=True)
class Posterior:
    problem: Assembly
    lo: np.ndarray
    hi: np.ndarray
    history: tuple
    values: tuple
    relevant: tuple
    basis: tuple = ()

    @property
    def best(self):
        return min(self.values,default=np.inf)

    def factor(self):
        w,P = np.linalg.eigh(sym(self.hi-self.lo))
        scale = np.linalg.norm(self.problem.hi,2)
        if w[0] < -1.e-8*scale:
            raise ValueError('Inconsistent host or measurement')
        mask = w > 1.e-10*scale
        return P[:,mask]*np.sqrt(w[mask])

    def observe(self,x,y):
        m = self.problem
        y = np.asarray(y)
        if x < 0 or x >= len(m.H):
            raise ValueError('Invalid architecture')
        if y.shape != m.p.shape or not np.isfinite(y).all() or y@m.p<=0:
            raise ValueError('Invalid displacement')
        h = m.H[x]
        load = m.p-h@(h.T@y)
        a,b = load-self.lo@y, self.hi@y-load
        scale = np.linalg.norm(m.hi,2)*np.linalg.norm(y)
        # Every new residual must be orthogonal to every previous
        # displacement. Project roundoff away only after checking this.
        P = np.eye(len(y))
        if self.basis:
            Q = np.column_stack(self.basis)
            P -= Q@Q.T
        v = P@y
        size = np.linalg.norm(v)
        if max(np.linalg.norm(a-P@a),np.linalg.norm(b-P@b)) > 1e-8*scale:
            raise ValueError('Violation of reciprocal work')
        informative = size > 1e-10*np.linalg.norm(y)
        def rank_one(r):
            if not informative or np.linalg.norm(r) <= 1e-13*scale:
                if np.linalg.norm(r) > 1e-8*scale:
                    raise ValueError('Inconsistent dependent response')
                return 0.
            r = P@r
            if v@r <= 0:
                raise ValueError('Negative residual energy')
            return np.outer(r,r)/(v@r)
        L,U = self.lo+rank_one(a),self.hi-rank_one(b)
        u = P@v
        s = Posterior(m,L,U,self.history+(int(x),),self.values+(float(m.p@y),),
                      self.relevant+((int(x),) if informative else ()),
                      self.basis+((u/np.linalg.norm(u),) if informative else ()))
        s.factor()
        return s

    def draws(self, seed, count, corrected=True):
        """Importance sample on the current slice. Only past informative actions enter."""
        C = self.factor()
        n = C.shape[1]
        if not n:
            return self.lo[None], np.ones(1)
        rng = np.random.default_rng(seed)
        # Two independent Wisharts, degrees n+1. Density constant on 0<W<I.
        A,B = rng.normal(size=(2,count,n,n+1))
        A,B = A@A.transpose(0,2,1), B@B.transpose(0,2,1)
        T = np.linalg.inv(np.linalg.cholesky(A+B))
        W = T@A@T.transpose(0,2,1)
        K = sym(self.lo+C@W@C.T)
        w = np.zeros(count)
        if corrected:
            for x in self.relevant:
                h = self.problem.H[x]
                w += np.linalg.slogdet(K+h@h.T)[1]
        return K, softmax(w)


def system(case,seed,scale=1,contrast=.65):
    m, host, _ = instance(case,seed,scale,contrast)
    mech = case.startswith('hanger')
    d = len(m.L)
    p = np.zeros(d)
    # Distributed load over a fixed set of interface pads. Two attachments,
    # each allowed to consume 1/3 or 2/3 of a unit support budget.
    if mech:
        p[1::2] = -1./10
        J = np.eye(d)[:,1::2]
    else:
        p[:] = 1./d
        J = np.eye(d)
    H, labels = [], []
    for i,j in combinations(range(J.shape[1]),2):
        for u in (1./3,2./3):
            H.append(J[:,[i,j]]*np.sqrt([u,1.-u]))
            labels.append((i,j,u))
    return Assembly(p,np.array(H),sym(np.linalg.inv(m.U)),sym(np.linalg.inv(m.L))),host,labels


def physical(host, problem, x):
    """Only one RHS, with the two chosen links assembled into the actual FE matrix."""
    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import spsolve
    port = host.port
    H = problem.H[x]
    ii,jj = np.nonzero(H)
    D = csc_matrix((H[ii,jj],(port[ii],jj)),shape=(host.ndof,H.shape[1]))
    rhs = np.zeros(host.ndof)
    rhs[port] = problem.p
    return spsolve(host.stiffness+D@D.T,rhs)[port]


def fantasy(m, K, ids):
    """Solve *hypothetical interface systems* for all choices, no FE call."""
    # K: (s,p,p) and m.H: (actions,p,2). Use Woodbury to share the inversions.
    inv = np.linalg.inv(K)
    G = inv[:,None,:,:]@m.H[ids]
    V = np.eye(m.H.shape[2])+m.H[ids].transpose(0,2,1)@G
    b = G.transpose(0,1,3,2)@m.p
    coeff = np.linalg.solve(V,b[...,None])
    return (inv@m.p)[:,None,:]-(G@coeff)[...,0]


def scores(state, ids, inv, low, seed, count, mode):
    """Evaluate identical posterior draws for active and same-information controls."""
    m = state.problem
    K,w = state.draws(seed,count,corrected=mode!='naive')
    y = fantasy(m,K,ids)
    J = y@m.p
    b = np.minimum(state.best,J)
    if mode=='mean':
        return w@J
    if mode=='ei':
        return w@b
    if mode=='blind':
        return w@np.maximum(b[:,:,None]-low,0.).sum(axis=2)
    H = m.H[ids]
    # Vectorized over samples, queried x, then rival j.
    r = y@state.hi-m.p+((y[:,:,None,:]@H)@H.transpose(0,2,1))[:,:,0,:]
    dot = np.sum(r*y,axis=2)
    flat = r.reshape(-1,r.shape[-1])
    num = (flat@(inv@m.p).T)**2
    denom = dot.reshape(-1,1)-np.sum((flat[None]@inv)*flat,axis=2).T
    raise_by = np.divide(num,denom,out=np.zeros_like(num),
                         where=denom>1.e-13*max(abs(dot).max(),1.e-15)).reshape(len(w),len(ids),-1)
    post = low+raise_by
    ix = np.arange(len(ids))
    post[:,ix,ix] = J
    room = np.maximum(b[:,:,None]-post,0.)
    if mode=='gap' or mode=='naive':
        return w@room.sum(axis=2)
    if mode=='count':
        return w@(room>1e-10).sum(axis=2)
    if mode=='max':
        return w@room.max(axis=2)
    if mode=='identify':
        return w@np.maximum(state.best-post,0.).sum(axis=2)
    raise ValueError(mode)


def choose(state, method, seed, count=16):
    m = state.problem
    ids = np.setdiff1d(np.arange(len(m.H)),np.array(state.history,dtype=int))
    inv = m.inverse(state.hi,ids)
    lower = (inv@m.p)@m.p
    if not len(lower) or (state.history and lower.min() >= state.best-1.e-10*max(1.,state.best)):
        return None
    use = lower < state.best-1.e-10*max(1.,state.best) if state.history else np.ones(len(ids),bool)
    ids,inv,low = ids[use],inv[use],lower[use]
    if not state.history or method=='nominal':
        score = (m.inverse((state.lo+state.hi)/2,ids)@m.p)@m.p
    elif method=='lower':
        score = low
    elif method=='width':
        score = low-(m.inverse(state.lo,ids)@m.p)@m.p
    else:
        score = scores(state,ids,inv,low,seed,count,method)
    return int(ids[np.lexsort((low,np.round(score,13)))[0]])
