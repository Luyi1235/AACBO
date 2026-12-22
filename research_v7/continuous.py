"""Continuous independent spring sizing. Certificates verified by dual displacements."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import sys
import numpy as np
from .sizing import model,choose,decision,physical
from .truss import truss
from .study import CASES
from .proof import accessible


def verify_pairs(m,A):
    # Cross-check every positive optimum with a full primal eigenproblem and
    # a displacement cut, and every impossibility with a pin-null witness.
    costs,sizes,dual,Z,good = m.solve(A)
    C = A-m.P@m.P.T/m.cap
    maxerr = 0.
    for i,H in enumerate(m.joint.H):
        Q = np.linalg.qr(H,mode='complete')[0][:,2:]
        Cq = Q.T@C@Q
        lam = np.linalg.eigvalsh(Cq)[0]
        if not good[i]:
            if lam>=0:
                raise ArithmeticError('Unproved impossibility')
            continue
        if lam<=0:
            raise ArithmeticError('Unsupported mechanism')
        D = C+(H*sizes[i])@H.T
        if np.linalg.eigvalsh(D)[0] < -1.e-8:
            raise ArithmeticError('Primal violation')
        v = H@dual[i]
        v -= Q@np.linalg.solve(Cq,Q.T@C@v)
        if np.any((H.T@v)**2 > m.weight[i]*(1.+1.e-7)):
            raise ArithmeticError('Not a valid displacement cut')
        # v' (C + H diag(s) H') v >= 0 implies price >= -v'C v.
        err = abs(costs[i]+v@C@v)/max(1.,costs[i])
        if err>1.e-6:
            raise ArithmeticError('Primal/dual gap')
        maxerr = max(maxerr,err)
    return costs.min(),maxerr


def run(job):
    c,seed,tol,methods = job
    m,h,pair = truss(seed) if c=='truss' else model(c,seed)
    rank = accessible(m)
    out = []
    for method in methods:
        state = m.joint.start()
        history = []
        for step in range(rank+1):
            region = m.region(state)
            low,up,i,j = region
            result = decision(region,tol)
            if result is not None:
                break
            x,size,angle = choose(m,state,region,method)
            trial = m.loaded(x,size,angle)
            y = physical(h,trial,0)
            state = m.update(state,trial,y)
            history.append(dict(step=step+1,lower=low[0][i],upper=up[0][j],
                                x=x,k1=size[0],k2=size[1],theta=angle,work=y@trial.p))
        else:
            raise ArithmeticError('Exceeded accessible rank')
        x,b = result
        check = None
        if x>=0:
            Y = np.column_stack([physical(h,m.loaded(x,b,a),0) for a in (0.,np.pi/2)])
            check = np.linalg.eigvalsh(m.P.T@Y)[-1]
            if check>m.cap+1.e-8:
                raise ArithmeticError('Invalid feasible certificate')
        out.append((dict(case=c,seed=seed,policy=method,tol=tol,rank=rank,pairs=len(pair),cap=m.cap,
                    tests=step,charged=step+2*(x>=0),x=x,k1=b[0] if x>=0 else None,
                    k2=b[1] if x>=0 else None,lower=low[0][i],upper=up[0][j],check=check),history))
    K = np.linalg.inv(h.audit_only())
    opt,err = verify_pairs(m,K)
    for row,history in out:
        row.update(opt=opt,dual_error=err)
        for t in history+[row]:
            if not np.isfinite(opt) and np.isfinite(t["upper"]):
                raise ArithmeticError("Finite bound for an infeasible problem")
            if t['lower']>opt+1.e-6*max(1.,opt) or t['upper']+1.e-6*max(1.,opt)<opt:
                raise ArithmeticError('Non-enclosing bounds')
        if np.isfinite(opt) != (row['x']>=0):
            raise ArithmeticError('Incorrect decision')
    return out


METHODS = ('predicted','adverse','middle','optimistic','axis','span')


def save(folder,workers):
    jobs = [(c,s,.001,METHODS) for s in range(610000,610024) for c in CASES+('truss',)]
    folder = Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers) as pool, (folder/'sizing.csv').open('w') as f, (
            folder/'sizing_steps.csv').open('w') as g:
        for i,batch in enumerate(pool.map(run,jobs)):
            for j,(row,steps) in enumerate(batch):
                key = {p:row[p] for p in ('case','seed','policy')}
                if not i and not j:
                    w = csv.DictWriter(f,fieldnames=list(row))
                    w.writeheader()
                    v = csv.DictWriter(g,fieldnames=list(key)+list(steps[0]))
                    v.writeheader()
                w.writerow(row)
                for t in steps:
                    v.writerow(dict(**key,**t))
            f.flush()
            g.flush()


if __name__=='__main__':
    save(sys.argv[1],int(sys.argv[2]))
