"""Tapered two-chord cantilever. A separate family of pin-jointed FE problems."""
from itertools import combinations
from functools import lru_cache
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from .problems import Host
from .coupled import Assembly,sym
from .sizing import Supports


def geometry(n):
    t = np.arange(n+1)/n
    points = np.vstack((np.c_[6*t,np.zeros(n+1)],np.c_[6*t,1.-.6*t]))
    chords = [(i,i+1,1.) for i in range(n)]+[(n+1+i,n+2+i,1.) for i in range(n)]
    ties = [(i,n+1+i,.6) for i in range(1,n+1)]
    braces = [(i,n+2+i,.5) for i in range(n)]+[(i+1,n+1+i,.5) for i in range(n)]
    return points,chords+ties+braces


def assemble(n,seed):
    xy,edges = geometry(n)
    A = np.zeros((2*len(xy),)*2)
    rng = np.random.default_rng(seed)
    blocks = np.repeat(rng.normal(size=6),n//6)
    for k,(i,j,area) in enumerate(edges):
        span = xy[i]-xy[j]
        length = np.linalg.norm(span)
        v = np.r_[span,-span]/length
        E = 1. if seed is None else 1.+.55*np.tanh(blocks[k%n]+.3*rng.normal())
        ix = np.array([2*i,2*i+1,2*j,2*j+1])
        A[np.ix_(ix,ix)] += (E*area/length)*np.outer(v,v)
    free = np.setdiff1d(np.arange(len(A)),[0,1,2*n+2,2*n+3])
    K = csc_matrix(A[np.ix_(free,free)])
    port = np.searchsorted(free,2*np.arange(2,n+1,2)+1)
    return Host(splu(K),port,len(free),K)


@lru_cache(maxsize=4)
def public(n):
    R = sym(assemble(n,None).audit_only())
    K = sym(np.linalg.inv(R))
    t = np.arange(2,n+1,2)/n
    P = np.column_stack((np.ones(len(t)),t-.5))
    P = P@np.linalg.inv(np.linalg.cholesky(P.T@R@P).T)
    pair = np.array(list(combinations(range(len(t)),2)))
    H = np.eye(len(t))[:,pair].transpose(1,0,2)
    length = 1.+.4*t
    w = length[pair]**2
    # Public cap from two reference springs with local k=2/R_jj.
    B = (H*(2./np.diag(R)[pair])[:,None,:])@H.transpose(0,2,1)
    cap = np.linalg.eigvalsh(P.T@np.linalg.solve(K+B,P))[:,-1].min()
    # Scale area units once so a reference tip link has order-one price.
    return Supports(Assembly(P[:,0],H,.45*K,1.55*K),P,w*R[-1,-1],cap),pair


def truss(seed,n=30):
    m,pair = public(n)
    return m,assemble(n,seed),pair
