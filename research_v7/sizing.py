"""Simultaneous choice of support locations and two independent continuous sizes."""
from dataclasses import dataclass,replace
from itertools import combinations
import numpy as np
from .robust import make
from .coupled import Assembly,physical,sym
from .problems import mesh


@dataclass(frozen=True)
class Supports:
    joint: Assembly
    P: np.ndarray
    weight: np.ndarray
    cap: float

    def solve(self,A):
        R,H,P = np.linalg.inv(A),self.joint.H,self.P
        J = H.transpose(0,2,1)
        E = np.linalg.inv(J@R@H)
        G = E@J@R@P
        F = sym(self.cap*np.eye(P.shape[1])-P.T@R@P+G.transpose(0,2,1)@J@R@P)
        if np.any(abs(np.linalg.eigvalsh(F)[:,0]) <= 1.e-11):
            raise ArithmeticError("Degenerate rigid-support limit requires a range check")
        good = np.linalg.eigvalsh(F)[:,0] > 1.e-11
        Z = np.zeros_like(E)
        a = G[good]
        Z[good] = sym(a@np.linalg.solve(F[good],a.transpose(0,2,1))-E[good])
        sizes, dual = optimum(Z,self.weight)
        cost = np.where(good,(sizes*self.weight).sum(axis=1),np.inf)
        return cost,sizes,dual,Z,good

    def loaded(self,x,sizes,angle):
        p = self.P@np.array([np.cos(angle),np.sin(angle)])
        # The experiment may only use the assembled candidate and one load.
        return Assembly(p,self.joint.H[[x]]*np.sqrt(sizes),self.joint.lo,self.joint.hi)

    def update(self,state,trial,y):
        # This path uses exact bounds only. No posterior sampling of historic sizes.
        s = replace(state,problem=trial).observe(0,y)
        return replace(s,problem=self.joint,relevant=())

    def mode(self,A,x,sizes):
        h = self.joint.H[x]
        invP = np.linalg.solve(A+(h*sizes)@h.T,self.P)
        e,V = np.linalg.eigh(self.P.T@invP)
        return float(np.arctan2(V[1,-1],V[0,-1])%np.pi), e[-1]

    def region(self,state):
        low = self.solve(state.hi)
        up = self.solve(state.lo)
        i,j = int(low[0].argmin()),int(up[0].argmin())
        return low,up,i,j


def optimum(Z,w):
    """Primal and rank-one dual optima of min w.s subject to diag(s)>=Z, s>=0."""
    a,b,q = Z[:,0,0],Z[:,1,1],Z[:,0,1]
    c = np.abs(q)
    root = np.sqrt(w[:,1]/w[:,0])
    x = np.maximum(-a,c*root)
    y = np.maximum(-b,np.divide(c*c,x,out=np.zeros_like(x),where=x>0))
    x = np.maximum(-a,np.divide(c*c,y,out=x.copy(),where=y>0))
    s = np.maximum(0.,np.column_stack((x+a,y+b)))
    v = np.sqrt(w)
    # u u' is a dual multiplier. Reduce its diagonal for a zero-sized link.
    v[:,0] = np.minimum(v[:,0],np.divide(c*v[:,1],x,out=v[:,0].copy(),where=x>0))
    v[:,1] = np.minimum(v[:,1],np.divide(c*v[:,0],y,out=v[:,1].copy(),where=y>0))
    v[:,1] *= np.where(q>=0,1.,-1.)
    v[(s.sum(axis=1)==0)] = 0.
    return s,v


def model(case,seed,scale=1,contrast=.65):
    m,h,_ = make(case,seed,scale,contrast)
    xy = mesh(case,scale)[-1]
    x = xy[:,0]-xy[:,0].mean()
    w = (1.+.25*(x/abs(x).max())**2)**2
    pairs = np.array(list(combinations(range(len(x)),2)))
    J = np.eye(len(m.P))[:,1::2] if case.startswith('hanger') else np.eye(len(m.P))
    H = J[:,pairs].transpose(1,0,2)
    return Supports(replace(m.joint,H=H),m.P,w[pairs],m.cap),h,pairs


def choose(m,state,region,method):
    low,up,i,j = region
    mid = (state.lo+state.hi)*.5
    if method=='predicted':
        cost,sizes,*_ = m.solve(mid)
        if np.isfinite(cost.min()):
            i = int(cost.argmin())
            size = sizes[i]
        else:
            size = low[1][i]
    else:
        size = low[1][i]
    if method=='adverse':
        theta = m.mode(state.lo,i,size)[0]
    elif method=='optimistic':
        theta = m.mode(state.hi,i,size)[0]
    elif method in ('middle','predicted'):
        theta = m.mode(mid,i,size)[0]
    elif method=='axis':
        theta = 0.
    elif method=='span':
        theta = None
    else:
        raise ValueError(method)
    # Fallback for a known critical direction. If an entire load plane at the
    # optimistic sizes is known, it is feasible under L, hence the gap is zero.
    H = m.joint.H[i]
    Y = np.linalg.solve(mid+(H*size)@H.T,m.P)
    W = sym(Y.T@(state.hi-state.lo)@Y)
    if theta is None or np.array([np.cos(theta),np.sin(theta)])@W@np.array(
            [np.cos(theta),np.sin(theta)]) < 1.e-8:
        v = np.linalg.eigh(W)[1][:,-1]
        theta = float(np.arctan2(v[1],v[0])%np.pi)
    if np.linalg.eigvalsh(W)[-1] < 1.e-10:
        if method=='predicted':
            return choose(m,state,region,'adverse')
        raise ValueError('Stalled')
    return i,size,theta


def decision(region,tol):
    low,up,i,j = region
    if not np.isfinite(low[0][i]):
        return (-1,None)
    if up[0][j]-low[0][i] <= tol*max(1.,up[0][j]) and np.isfinite(up[0][j]):
        return j,up[1][j]
    return None
