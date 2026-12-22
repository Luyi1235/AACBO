"""End-to-end adaptive tests. Every action is an assembled FE response."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from pathlib import Path
import csv
import sys
import numpy as np
from .robust import make, choose, physical
from .arcs import library
from .study import CASES
from .proof import accessible,oracle

PILOT = ('cheapest','upper','fixed','width','nominal','point','joint','count','worst','angle','local','grid','naive')


def run(job):
    c,seed,scale,contrast,methods,samples = job
    m,host,labels = make(c,seed,scale,contrast)
    d = len(m.P)
    rows = []
    audit = []
    for method in methods:
        state = m.joint.start()
        log = []
        plan = query = verify = 0.
        active, j, dep = m.classify(state)
        while len(active):
            step = len(log)+1
            if step>d:
                raise ArithmeticError('Exceeded dimension limit')
            t = perf_counter()
            x,a = choose(m,state,method,1000000+seed*100+step,samples)
            plan += perf_counter()-t
            trial = m.loaded(x,a)
            t = perf_counter()
            y = physical(host,trial,x)
            query += perf_counter()-t
            t = perf_counter()
            state = m.update(state,x,a,y)
            audit.append((x,a,y,state.lo,state.hi))
            old, val = len(active), int(dep[active].sum())
            active,j,dep = m.classify(state)
            plan += perf_counter()-t
            if state.factor().shape[1] != d-step:
                raise ArithmeticError('Dependent test')
            log.append(dict(step=step,x=x,theta=a,work=trial.p@y,before=old,remaining=len(active),
                            phi=val,after=int(dep[active].sum()),cert=j))
        check = None
        if j>=0:
            t = perf_counter()
            W = np.column_stack([physical(host,m.loaded(j,u),j) for u in (0.,np.pi/2)])
            check = np.linalg.eigvalsh(m.P.T@W)[-1]
            verify = perf_counter()-t
            if check>m.cap+1.e-9:
                raise ArithmeticError('Infeasible output')
        common = dict(case=c,seed=seed,scale=scale,contrast=contrast,samples=samples,policy=method,
                      ndesign=len(labels),dimension=d,dof=host.ndof,cap=m.cap,choice=j,
                      cost=m.price[j] if j>=0 else None,check=check,tests=len(log),
                      charged=len(log)+2*(j>=0),plan_s=plan,solve_s=query,check_s=verify)
        rows.append((common,log))
    # Performed after every policy. No audit response is used in planning.
    K = np.linalg.inv(host.audit_only())
    truth = m.work(K,np.arange(len(m.price)))
    feasible = np.flatnonzero(truth<=m.cap)
    k = int(feasible[0]) if len(feasible) else -1
    lower,probe,angle = oracle(m,K,truth)
    rank = accessible(m)
    err = 0.
    for x,a,y,L,U in audit:
        H = m.joint.H[x]
        err = max(err,np.linalg.norm((K+H@H.T)@y-m.loaded(x,a).p))
        if min(np.linalg.eigvalsh(K-L)[0],np.linalg.eigvalsh(U-K)[0]) < -1.e-8 or err>1.e-8:
            raise ArithmeticError('Interval or equilibrium error')
    for common,_ in rows:
        j = common['choice']
        if j>=0:
            if k<0 or abs(m.price[k]-m.price[j])>1.e-10 or abs(truth[j]-common['check'])>1.e-8:
                raise ArithmeticError('Suboptimal output')
        elif k>=0:
            raise ArithmeticError('Missed feasible design')
        if not lower<=common['tests']<=rank:
            raise ArithmeticError('Violates proof bounds')
        common.update(lower=lower,rank=rank,single=probe,oracle_theta=angle,optimum=k,feasible=len(feasible),ordered=2*(k+1 if k>=0 else len(labels)),
                      max_residual=err,threshold_margin=min(abs(truth-m.cap)))
    return rows


def save(folder, name, jobs, workers):
    folder = Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    library()
    with ProcessPoolExecutor(workers) as pool, (folder/(name+'.csv')).open('w') as f, (
            folder/(name+'_steps.csv')).open('w') as g:
        for i,batch in enumerate(pool.map(run,jobs)):
            for k,(row,steps) in enumerate(batch):
                key = {p:row[p] for p in ('case','seed','scale','contrast','policy')}
                if not i and not k:
                    w = csv.DictWriter(f,fieldnames=list(row))
                    w.writeheader()
                    v = csv.DictWriter(g,fieldnames=list(key)+list(steps[0]))
                    v.writeheader()
                w.writerow(row)
                for step in steps:
                    v.writerow(dict(**key,**step))
            f.flush()
            g.flush()
            if (i+1)%8==0:
                print(name,i+1,'/',len(jobs),flush=True)


if __name__=='__main__':
    save(sys.argv[1],'trial',[(c,s,1,.65,PILOT,8) for s in range(310000,310008)
                             for c in CASES],int(sys.argv[2]))
