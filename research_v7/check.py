"""Standalone verification. NumPy only, no optimizer, FE matrices or hidden fields."""
from pathlib import Path
import sys
import numpy as np


def check(ok):
    if not ok:
        raise ArithmeticError('Invalid certificate')


def sym(M):
    return (M+M.T)*.5


def endpoints(records,H,P,L,U):
    # Batch Schur complements, independent of the sequential implementations.
    Y = records[:,4:].T
    ix = records[:,0].astype(int)
    check(np.all((ix>=0)&(ix<len(H))) and np.all(records[:,1:3]>=0))
    B = (H[ix]*records[:,None,1:3])@H[ix].transpose(0,2,1)
    T = P@np.stack([np.cos(records[:,3]),np.sin(records[:,3])])-np.einsum('tij,jt->it',B,Y)
    check(np.allclose(Y.T@T,T.T@Y,atol=1.e-9,rtol=1.e-9))
    def update(D):
        G = sym(Y.T@D)
        np.linalg.cholesky(G)
        return sym(D@np.linalg.solve(G,D.T))
    lo = L+update(T-L@Y)
    hi = U-update(U@Y-T)
    for A in (lo,hi):
        check(np.allclose(A@Y,T,atol=2.e-8,rtol=1.e-8))
    check(np.linalg.eigvalsh(hi-lo).min()>-1.e-8)
    return lo,hi


def lower_cost(C,H,w):
    # H has orthonormal columns. Build a feasible displacement witness in
    # the orthogonal complement instead of using the planning Schur formula.
    check(np.allclose(H.T@H,np.eye(2)))
    Q = np.linalg.qr(H,mode='complete')[0][:,2:]
    R = Q.T@C@Q
    if np.linalg.eigvalsh(R)[0]<0:
        return np.inf
    V = H-Q@np.linalg.solve(R,Q.T@C@H)
    Z = -sym(V.T@C@V)
    # Independently maximize the quadratic cut over four box edges and the origin.
    r = np.sqrt(w)
    scores = [0.]
    for i,j in [(0,1),(1,0)]:
        for sign in (-1,1):
            u = r.copy()
            u[i] *= sign
            for b in [-r[j],r[j],np.clip(-Z[j,i]*u[i]/Z[j,j],-r[j],r[j]) if Z[j,j]<0 else 0.]:
                u[j] = b
                v = V@u
                check(np.all((H.T@v)**2<=w*(1.+1.e-8)))
                scores.append(-v@C@v)
    return max(scores)


def verify(file):
    total = {'main':0,'sizing':0}
    with np.load(file,allow_pickle=False) as f:
        for key in f.files:
            if not key.endswith('_decision'):
                continue
            code = key[:-9]
            group = code.split('_')[0]
            prefix = code.rsplit('_',1)[0]+'_'
            P,H,L,U,cap,w = (f[prefix+k] for k in ('P','H','L','U','cap','price'))
            lo,hi = endpoints(f[code],H,P,L,U)
            C = P@P.T/cap
            decision = f[key]
            j = int(decision[0])
            check(-1<=j<len(H))
            if group=='main':
                check(np.all(f[code][:,1:3]==1.))
                D = H@H.transpose(0,2,1)-C
                cheaper = np.ones(len(H),bool) if j<0 else w<w[j]-1.e-10
                if j>=0:
                    check(np.linalg.eigvalsh(lo+D[j])[0]>=-1.e-9)
                check(np.all(np.linalg.eigvalsh(hi+D[cheaper])[:,0]<0.))
            else:
                lb = min(lower_cost(hi-C,h,p) for h,p in zip(H,w))
                if j<0:
                    check(np.isposinf(lb))
                else:
                    b = decision[1:3]
                    cost = b@w[j]
                    check(np.all(b>=0) and np.isfinite(lb))
                    check(np.linalg.eigvalsh(lo-C+(H[j]*b)@H[j].T)[0]>=-1.e-8)
                    check(np.allclose([lb,cost],decision[3:5],atol=1.e-7,rtol=1.e-7))
                    check(decision[5]==.001 and (cost-lb)<=.0010001*max(1.,cost))
            total[group] += 1
    return total


if __name__=='__main__':
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results/raw/readings.npz'
    counts = verify(path)
    check(counts=={'main':128,'sizing':120})
    print(counts)
