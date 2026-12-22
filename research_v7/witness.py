"""Retrospective use of actual optimum to check the short-witness theorem.
No output from this file is available to online policies.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from .continuous import CASES,model,truss,physical
from .study import export


def demo():
    out = []
    for seed in range(610000,610024):
        for c in CASES+('truss',):
            m,h,_ = truss(seed) if c=='truss' else model(c,seed)
            K = np.linalg.inv(h.audit_only())
            costs,sizes,*_ = m.solve(K)
            x = int(costs.argmin())
            price = costs[x]
            if not np.isfinite(price) or price<=1.e-9:
                continue
            s = sizes[x]
            H = m.joint.H[x]
            B = (H*s)@H.T
            A,G = [m.P.T@np.linalg.solve(T+B,m.P) for T in (m.joint.lo,K)]
            e,V = eigh(A-m.cap*np.eye(2),A-G)
            v = np.linalg.eigh(G)[1][:,-1]
            angle = np.arctan2(v[1],v[0])
            def post(state,a):
                trial = m.loaded(x,s,a)
                return m.update(state,trial,physical(h,trial,0))
            def lb(a):
                state = post(m.joint.start(),a)
                return m.solve(state.hi)[0][x]
            sharp = lb(angle)
            wrong = lb(angle+np.pi/2)
            state = m.joint.start()
            for v in V[:,e>1.e-10].T:
                state = post(state,np.arctan2(v[1],v[0]))
            z = m.solve(state.lo)[0][x]
            discrepancy = max(abs(sharp-price),abs(z-price))/max(1.,price)
            if discrepancy>1.e-6:
                raise ArithmeticError('Witness mismatch')
            out.append(dict(case=c,seed=seed,pair=x,price=price,mode_gap=np.ptp(np.linalg.eigvalsh(G)),
                            depth=sum(e>1.e-10),critical_lower=sharp,orthogonal_lower=wrong,
                            after_upper=z,scaled_error=discrepancy))
    return out


if __name__=='__main__':
    export(Path(__file__).parent/'results','oracle',demo())
