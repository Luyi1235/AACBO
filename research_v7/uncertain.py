"""Offline check of existing decisions with bounded error and host drift."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .coupled import physical,sym
from .robust import make
from .study import export


def minorants(V,R,eps):
    """If D is PSD and ||(D V - R)_j|| <= eps_j, yield guaranteed lower bounds on D."""
    n = len(V)
    yield np.zeros((n,n))
    G = sym(V.T@R)
    e,Q = np.linalg.eigh(G)
    valid = e>1.e-10*max(e[-1],1.e-14)
    if not np.any(valid):
        return
    X = R@(Q[:,valid]/e[valid])@Q[:,valid].T
    S = R@X.T
    M = sym(S+S.T-X@G@X.T)
    W = np.eye(n)-.5*X@V.T
    T = X*eps
    norm = np.linalg.norm(W,2)*np.linalg.norm(T,2)
    k = np.sqrt(V.shape[1])
    yield M-2*k*norm*np.eye(n)
    if norm:
        r = np.linalg.norm(T,2)/np.linalg.norm(W,2)
        for alpha in (r/10,r,10*r):
            yield M-k*(alpha*(W@W.T)+(T@T.T)/alpha)


def robust_check(m,acts,obs,rho,eta):
    """Return a certified discrete optimum, -1 for no solution, None to abstain.
    Errors in reference-energy coordinates are bounded relative to the observation.
    eta bounds the spectral norm of the host deviation in those coordinates.
    """
    if rho<0 or eta<0:
        raise ValueError('Negative uncertainty radius')
    R = np.linalg.cholesky(.5*(m.joint.lo+m.joint.hi))
    inv = np.linalg.inv(R)
    L,U = (sym(inv@A@inv.T) for A in (m.joint.lo,m.joint.hi))
    I = np.eye(len(L))
    V = R.T@np.column_stack(obs)
    targets,eps = [],[]
    for (x,a),v in zip(acts,V.T,strict=True):
        H = inv@m.joint.H[x]
        B = H@H.T
        targets.append(inv@m.loaded(x,a).p-B@v)
        eps.append(((np.linalg.norm(U+B,2)+eta)*rho+eta)*np.linalg.norm(v))
    T = np.column_stack(targets)
    blocks = sym(inv@m.blocks@inv.T)
    # Intersect conclusions across all rigorous bounds, without adding the bounds.
    safe = np.zeros(len(blocks),bool)
    rejected = np.zeros(len(blocks),bool)
    for bound in minorants(V,T-L@V,np.array(eps)):
        safe |= np.linalg.eigvalsh(blocks+L+bound-eta*I)[:,0]>1.e-10
    for bound in minorants(V,U@V-T,np.array(eps)):
        rejected |= np.linalg.eigvalsh(blocks+U-bound+eta*I)[:,0]<-1.e-10
    if np.any(safe & rejected):
        raise ValueError('Inconsistent record or radii')
    if np.all(rejected):
        return -1
    if np.any(safe):
        j = np.flatnonzero(safe)[0]
        if np.all(rejected[m.price<m.price[j]-1.e-10]):
            return int(j)
    return None


def run(job):
    c,seed,acts = job
    m,h,_ = make(c,seed)
    L = np.linalg.cholesky(.5*(m.joint.lo+m.joint.hi))
    rng = np.random.default_rng(seed+85000)
    q = rng.choice([-1.,1.],len(m.price))
    noise = rng.normal(size=(len(acts),len(m.P)))
    noise /= np.linalg.norm(noise,axis=1)[:,None]
    out = []
    # One frozen action sequence, independent remeasurements for each scenario.
    for rho,eta in [(0.,0.)]+[(e,v) for e in (1.e-5,1.e-4,1.e-3,1.e-2) for v in (0.,e)]:
        scale = 1.+q*eta/1.65
        obs = []
        for (x,a),z in zip(acts,noise):
            modified = replace(h,stiffness=h.stiffness*scale[x])
            y = physical(modified,m.loaded(x,a),x)
            noise_y = np.linalg.solve(L.T,z)*np.linalg.norm(L.T@y)*rho/(1.+rho)
            obs.append(y+noise_y)
        decision = robust_check(m,acts,obs,rho,eta)
        K = np.linalg.inv(h.audit_only())
        H = m.joint.H
        J = m.P.T@np.linalg.solve(K*scale[:,None,None]+H@H.transpose(0,2,1),m.P)
        true = np.flatnonzero(np.linalg.eigvalsh(J)[:,-1]<=m.cap)
        if decision is not None:
            if ((decision>=0)!=bool(len(true)) or
                (decision>=0 and (decision not in true or
                 abs(m.price[decision]-m.price[true[0]])>1.e-10))):
                raise ArithmeticError('False certificate')
        out.append(dict(case=c,seed=seed,rho=rho,eta=eta,tests=len(acts),
                        certified=int(decision is not None),choice=decision,
                        optimum=true[0] if len(true) else -1))
    return out


if __name__=='__main__':
    folder = Path(sys.argv[1])
    data = pd.read_csv(folder/'main_steps.csv')
    jobs = [(c,s,list(zip(b.x,b.theta))) for (c,s),b in data[data.policy=='point'].groupby(['case','seed'])]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        export(folder,'uncertainty',[row for batch in pool.map(run,jobs) for row in batch])
