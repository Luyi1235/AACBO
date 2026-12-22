"""Conventional Galerkin projection with two-sided residual correction."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from pathlib import Path
from .study import CASES
from .robust import choose,make,physical
from .proof import accessible
from .arcs import library
from .coupled import sym
from .study import export


class Galerkin:
    def __init__(self,m):
        self.m = m
        B = m.joint.H@m.joint.H.transpose(0,2,1)
        self.B = B
        self.G = np.linalg.inv(np.stack([m.joint.hi+B,m.joint.lo+B]))
        self.lower = np.full(len(B),-np.inf)
        self.upper = -self.lower
        self.direction = np.zeros(len(B))
        self.Y,self.T = [],[]

    def add(self,x,a,y):
        self.Y.append(y)
        self.T.append(self.m.loaded(x,a).p-self.B[x]@y)

    def assess(self):
        m = self.m
        if self.Y:
            Q,R = np.linalg.qr(np.column_stack(self.Y),mode='reduced')
            Z = np.linalg.solve(R.T,np.column_stack(self.T).T).T
            AQ = Z+self.B@Q
            W = np.linalg.solve(sym(Q.T@AQ),Q.T@m.P)
            J = sym(m.P.T@Q@W)
            res = m.P-AQ@W
            bounds = J+res.transpose(0,2,1)@self.G@res
        else:
            bounds = m.P.T@self.G@m.P
        vals,vec = np.linalg.eigh(sym(bounds))
        a,b = vals[:,:,-1]
        update = b<self.upper
        v = vec[1,update,:,-1]
        self.direction[update] = np.arctan2(v[:,1],v[:,0])%np.pi
        self.lower = np.maximum(self.lower,a)
        self.upper = np.minimum(self.upper,b)
        safe = np.flatnonzero(self.upper<=m.cap+1.e-10)
        j = safe[0] if len(safe) else -1
        active = self.lower<=m.cap+1.e-10
        if j>=0:
            active &= m.price<m.price[j]-1.e-10
        return np.flatnonzero(active),j

    def next(self,x):
        a = self.direction[x]
        P = self.m.P
        if self.Y:
            Y,T = np.column_stack(self.Y),np.column_stack(self.T)
            Q = np.linalg.qr(T+self.B[x]@Y,mode='reduced')[0]
            R = P-Q@(Q.T@P)
            if np.linalg.norm(R@np.array([np.cos(a),np.sin(a)]))<1.e-6:
                v = np.linalg.eigh(R.T@R)[1][:,-1]
                a = np.arctan2(v[1],v[0])%np.pi
        return x,a


def run(job):
    c,s = job
    m,h,_ = make(c,s)
    n = accessible(m)
    rows = []
    traces = []
    for policy in ('ritz','upper','point'):
        rb = Galerkin(m)
        state = m.joint.start()
        first = n+1
        for t in range(n+1):
            ids,win = rb.assess()
            active,j,_ = m.classify(state)
            # The same observed span is used in both methods.
            lower = m.work(state.hi,np.arange(len(m.price)))
            upper = m.work(state.lo,np.arange(len(m.price)))
            if np.any(lower<rb.lower-1.e-8) or np.any(upper>rb.upper+1.e-8):
                raise ArithmeticError('Sharp bounds should dominate Ritz')
            if not len(active):
                first = min(first,t)
            traces.append(dict(case=c,seed=s,policy=policy,step=t,ritz_left=len(ids),
                               exact_left=len(active),ritz_width=np.mean(rb.upper-rb.lower),
                               exact_width=np.mean(upper-lower)))
            if policy=='ritz':
                if not len(ids):
                    j = win
                    break
                x,a = rb.next(ids[0])
            else:
                if not len(active):
                    break
                x,a = choose(m,state,policy,0,1)
            traces[-1].update(x=x,theta=a)
            y = physical(h,m.loaded(x,a),x)
            rb.add(x,a,y)
            state = m.update(state,x,a,y)
        else:
            raise ArithmeticError('Over budget')
        if j>=0:
            Y = np.column_stack([physical(h,m.loaded(j,a),j) for a in (0.,np.pi/2)])
            if np.linalg.eigvalsh(m.P.T@Y)[-1]>m.cap+1.e-8:
                raise ArithmeticError('Infeasible design')
        rows.append(dict(case=c,seed=s,policy=policy,tests=t,exact_on_path=first,
                        ritz_unresolved=len(ids),x=j,charged=t+2*(j>=0)))
    K = np.linalg.inv(h.audit_only())
    true = np.flatnonzero(m.work(K,np.arange(len(m.price)))<=m.cap)
    for row in rows:
        j = row['x']
        if (j>=0)!=bool(len(true)) or (j>=0 and abs(m.price[j]-m.price[true[0]])>1.e-10):
            raise ArithmeticError('Wrong winner')
    return rows,traces


if __name__=='__main__':
    library()
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        records = list(pool.map(run,[(c,s) for s in range(710000,710032) for c in CASES]))
    for k,tag in enumerate(('ritz','ritz_steps')):
        data = [r for result in records for r in result[k]]
        export(Path(sys.argv[1]),tag,data)
