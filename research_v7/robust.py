"""Minimum attachment cost at bounded worst-case compliance over a load ellipse."""
from dataclasses import dataclass,replace
from itertools import combinations
import numpy as np
from .coupled import Assembly, sym, physical
from .problems import instance,mesh
from .arcs import sweep,at


@dataclass(frozen=True)
class Design:
    joint: Assembly
    P: np.ndarray
    price: np.ndarray
    cap: float

    @property
    def blocks(self):
        H = self.joint.H
        return H@H.transpose(0,2,1) - (self.P@self.P.T)/self.cap

    def work(self, K, ids):
        return np.linalg.eigvalsh(self.P.T@self.joint.inverse(K,ids)@self.P)[:,-1]

    def classify(self,s):
        L = np.linalg.eigvalsh(s.lo+self.blocks)
        U = np.linalg.eigvalsh(s.hi+self.blocks)
        depth = np.sum(L < -1.e-10,axis=1)
        safe = np.flatnonzero(depth == 0)
        j = safe[0] if len(safe) else -1
        active = U[:,0] >= -1.e-10
        if j >= 0:
            active &= self.price < self.price[j]-1.e-10
        return np.flatnonzero(active), j, depth

    def loaded(self,x,angle):
        return replace(self.joint,p=self.P@np.array([np.cos(angle),np.sin(angle)]))

    def update(self,s,x,angle,y):
        t = replace(s,problem=self.loaded(x,angle)).observe(x,y)
        return replace(t,problem=self.joint)


def make(case,seed,scale=1,contrast=.65):
    ref,h,_ = instance(case,seed,scale,contrast)
    lo, hi = sym(np.linalg.inv(ref.U)),sym(np.linalg.inv(ref.L))
    xy = mesh(case,scale)[-1]
    d = len(lo)
    mech = case.startswith('hanger')
    J = np.eye(d)[:,1::2] if mech else np.eye(d)
    # Two modes: a distributed load and a balanced differential load.
    x = xy[:,0]-xy[:,0].mean()
    P = J@np.column_stack([np.ones(len(x)), x/np.sqrt(np.mean(x*x))])/len(x)
    R = np.linalg.inv((lo+hi)*.5)
    # Fix the load ellipse from the unit-material reference, never the true host.
    P = P@np.linalg.inv(np.linalg.cholesky(P.T@R@P).T)
    # Each pad connects to a vertical link of prescribed length. Volume at
    # fixed modulus scales as stiffness times length squared.
    length = 1.+.25*(x/abs(x).max())**2
    rows=[]
    for i,j in combinations(range(len(x)),2):
        for k in (.5,1.,2.):
            rows.append((round(.5*k*(length[i]**2+length[j]**2),12),i,j,k))
    rows.sort()
    H = np.stack([np.sqrt(k/2.)*J[:,[i,j]] for _,i,j,k in rows])
    price = np.array([cost for cost,*_ in rows])
    m = Assembly(P[:,0],H,lo,hi)
    middle = [i for i,t in enumerate(rows) if t[-1]==1.]
    cap = np.linalg.eigvalsh(P.T@m.inverse((lo+hi)*.5,middle)@P)[:,-1].min()
    return Design(m,P,price,float(cap)),h,rows


def forms(design, state, ids, K, probes):
    """Each candidate gives two sign tests per scenario in the 2-D load plane."""
    H, P = design.joint.H[probes],design.P
    B = H@H.transpose(0,2,1)
    # scenarios x test designs x physical dofs x two loads
    Y = np.linalg.solve(K[:,None]+B,P)
    # Return test design x scenario x objective candidate x event x [1,cos2t,sin2t].
    dest = np.empty((len(probes),len(K),len(ids),2,3))
    for h,(T,sign) in enumerate(((state.hi,1.),(state.lo,-1.))):
        X = np.linalg.inv(T+design.blocks[ids])
        D = sign*(T-K)
        r = D[:,None]@Y
        # Restrict each downdate to the action's response plane.
        for col in range(2):
            v = r[...,col].reshape(-1,len(T))
            vX = v[None]@X
            for other in range(col,2):
                u = r[...,other].reshape(-1,len(T))
                direct = np.sum(v*Y[...,other].reshape(u.shape),axis=-1)
                gain = np.sum(vX*u,axis=-1)-sign*direct
                slot = 2 if col!=other else col
                dest[:,:,:,h,slot] = sign*gain.reshape(len(ids),len(K),len(probes)).transpose(2,1,0)
    # h=0: b'M^{-1}b - y'b > 0. h=1: -a'N^{-1}a - y'a > 0.
    a,b = dest[...,0].copy(),dest[...,1].copy()
    dest[...,0],dest[...,1] = (a+b)/2,(a-b)/2
    return dest


def critical(design,K,x):
    M = design.P.T@design.joint.inverse(K,[x])[0]@design.P
    u = np.linalg.eigh(M)[1][:,-1]
    return float(np.arctan2(u[1],u[0])%np.pi)


def choose(design,state,method,seed,samples=12):
    ids,j,depth = design.classify(state)
    if not len(ids):
        return None
    if method not in ('joint','point','point_angle','point_worst','point_count','point_local',
                      'point_grid','local','worst','grid','count','angle','naive','cheapest',
                      'upper','fixed','width','nominal','pair','ordered'):
        raise ValueError(method)
    mid = (state.hi+state.lo)/2
    cheapest = int(ids[0])
    def residual(x,theta):
        p = design.loaded(x,theta).p
        q = design.joint.inverse(mid,[x])[0]@p
        return q@(state.hi-state.lo)@q
    def reliable(x,theta):
        if residual(x,theta) <= 1.e-8:
            T = design.joint.inverse(mid,[x])[0]@design.P
            v = np.linalg.eigh(T.T@(state.hi-state.lo)@T)[1][:,-1]
            theta = float(np.arctan2(v[1],v[0])%np.pi)
        if residual(x,theta) <= 1.e-10:
            raise ValueError('Uninformative action')
        return int(x),theta
    if method=='pair':
        # Complete the same admissible test on axes 0 and pi/2 whenever unresolved.
        return reliable(cheapest,np.pi/2 if cheapest in state.history else 0.)
    if method=='ordered':
        # Complete two axes on a nominally affordable structure, skipping proved choices.
        if state.history and state.history[-1] in ids:
            return reliable(state.history[-1],np.pi/2)
        ok = ids[design.work(mid,ids)<=design.cap]
        x = ok[0] if len(ok) else ids[np.argmin(design.work(mid,ids))]
        return reliable(x,0.)
    if method=='cheapest':
        return reliable(cheapest,critical(design,mid,cheapest))
    if method=='upper':
        return reliable(cheapest,critical(design,state.lo,cheapest))
    if method=='fixed':
        return reliable(cheapest,0.)
    if method=='width':
        width = design.work(state.lo,ids)-design.work(state.hi,ids)
        x = ids[width.argmax()]
        return reliable(x,critical(design,state.lo,x))
    if method=='nominal':
        ok = ids[design.work(mid,ids)<=design.cap]
        x = ok[0] if len(ok) else ids[np.argmin(design.work(mid,ids))]
        return reliable(x,critical(design,mid,x))
    if method.startswith('point'):
        K,w = mid[None], np.ones(1)
    else:
        K,w = state.draws(seed,samples,method!='naive')
    probes = ids[:1] if method in ('angle','point_angle') else ids
    d = depth[ids]
    price = np.searchsorted(design.price[ids],design.price[ids]).astype(np.int32)
    best = None
    for start in range(0,len(probes),12):
        group = probes[start:start+12]
        coef = forms(design,state,ids,K,group)
        for x,Q in zip(group,coef):
            if method in ('local','point_local'):
                ix = np.flatnonzero(ids==x)[0]
                Q[:,:ix] = 0.
                Q[:,ix+1:] = 0.
            if method in ('worst','point_worst'):
                angle = critical(design,mid,x)
                cost = at(Q,w,d,price,angle)
            elif method in ('grid','point_grid'):
                options = np.arange(8)*np.pi/8
                v = [at(Q,w,d,price,a) for a in options]
                angle, cost = options[np.argmin(v)],min(v)
            else:
                cost,angle,_ = sweep(Q,w,d,price,method in ('count','point_count'))
            key = round(cost,9),int(x),angle
            if best is None or key < best:
                best = key
    return reliable(*best[1:])
