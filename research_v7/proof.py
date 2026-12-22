"""A posteriori limitations of *any* adaptive method using these observations."""
import numpy as np
from .robust import forms
from .arcs import sweep


def accessible(m):
    return np.linalg.matrix_rank(np.column_stack((m.P,*m.joint.H)))


def oracle(m,K,truth):
    """Offline only. A 1-test witness or a lower bound on the tests needed.
    For exclusion all inequalities are strict, so a solitary root cannot suffice.
    For feasible outputs a zero-width certification event could be an equality.
    Use just the unconditional inertia lower bound in that case.
    """
    state = m.joint.start()
    ids,_,dep = m.classify(state)
    good = np.flatnonzero(truth<=m.cap)
    if not len(ids):
        return 0,-1,0.
    if len(good):
        tied = good[m.price[good] <= m.price[good[0]]+1.e-10]
        return max(1, int(dep[tied].min())),-1,0.
    price = np.searchsorted(m.price[ids],m.price[ids]).astype(np.int32)
    for start in range(0,len(m.price),24):
        probes = np.arange(start,min(start+24,len(m.price)))
        for x,Q in zip(probes,forms(m,state,ids,K[None],probes)):
            # All initial candidates need a strict infeasibility witness.
            Q[:,:,1] = 0.
            cost,a,_ = sweep(Q,np.ones(1),dep[ids],price,True)
            if cost<.5:
                H = m.joint.H[x]
                y = np.linalg.solve(K+H@H.T,m.loaded(x,a).p)
                post = m.update(state,x,a,y)
                active,j,_ = m.classify(post)
                if not len(active) and j<0:
                    return 1,int(x),a
                # Fail conservatively if the winning sector is too close to a root.
                return 1,-1,0.
    return 2,-1,0.


def directions(m,K,x):
    """Oracle proof of feasible x from the initial bracket, strictly interior K."""
    from scipy.linalg import eigh
    H = m.joint.H[x]
    G0,G = [m.P.T@np.linalg.solve(T+H@H.T,m.P) for T in (m.joint.lo,K)]
    if np.linalg.eigvalsh(G)[-1] > m.cap+1.e-10:
        raise ValueError('Infeasible')
    lam,V = eigh(G0-m.cap*np.eye(len(G0)),G0-G)
    return V[:,lam>1.e-10]
