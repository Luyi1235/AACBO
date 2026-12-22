"""Independent dimensionless, linear-elastic test of the same transfer rule.

Three axial bars meet at a loaded pin. The rigid base has one vertical spring
and is otherwise restrained. Only stress is a constraint. Not a design code.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from aacbo import Learned,Effects
from aacbo.effects import EffectGP
from aacbo.gp import matern
from research_v2.report import export
from .bridge import Bridge,project
from .score import gains,realized,Ledger
from .policy import choice,update

METHODS=('Local','Direct','Work','Half','Gain','EI','Energy')
SEEDS=range(1450000,1482000,1000)
L=np.array([np.sqrt(2.),1.,np.sqrt(2.)])
G=np.array([[1.,1.],[0.,1.],[-1.,1.]])/L[:,None]
SPEC=Learned('response',tuple('abcd'),(.5,)*4,0.,1.,rho='effects',nugget=.0001,
             effects=Effects((0.,)*5,(1.,)*5,(1.,)*5,1.))


def evaluate(x,case):
    if case not in ('aligned','changed'):
        raise ValueError(case)
    b=x['branch']
    areas=np.array(x['z'][:3])
    d=x['z'][3]
    assert abs(L@areas+d-2.5)<1.e-10
    f=np.array([-.6 if case=='changed' and b=='B' else .6,-1.])
    K=G.T@np.diag(areas/L)@G
    u=np.linalg.solve(K,f)
    s=(G@u)/L
    assert np.allclose(G.T@(areas*s),f)
    W=float(f@u)
    k=3*d if b=='A' else 4*d**1.5
    j=W+f[1]**2/k
    g=float(np.max(np.abs(s))-1.45)
    return dict(design=x,work=W,objective=float(j),feasible=g<=0.,stress=g,status='complete')


def inputs(seed):
    gen=np.random.default_rng(seed)
    def point(b):
        volumes=.12+2.02*gen.dirichlet(np.ones(4))
        return dict(branch=b,z=tuple(volumes/np.r_[L,1.]))
    return [point(b) for _ in range(102) for b in ('A','B')]


def gp(X,groups,y):
    return EffectGP(SPEC,X,groups,y,matern)


def forecast(rows,pts,seed):
    x=np.array([r['design']['z'] for r in rows])
    y,w,g=(np.array([r[k] for r in rows]) for k in ('objective','work','stress'))
    groups=np.array([r['design']['branch'] for r in rows])
    all_model=gp(x,groups,y)
    best=min((r['objective'] for r in rows if r['feasible']),default=None)
    z=ndtri(qmc.Sobol(2,scramble=True,seed=seed).random_base2(7)).T
    scores=np.empty((3,len(pts),128))
    mu=np.empty((3,len(pts)))
    beta={}
    for b in ('A','B'):
        ids=[i for i,t in enumerate(pts) if t['branch']==b]
        if not ids:
            continue
        test=np.array([pts[i]['z'] for i in ids])
        mask=groups==b
        target=gp(x[mask],groups[mask],y[mask])
        link=Bridge(all_model,target,b,w,y)
        beta[b]=link.beta
        raw,transfer=link.predict(test)
        direct,sd,_=all_model.project(test,b)
        # A branch-private stress surrogate in all policies.
        stress=gp(x[mask],groups[mask],g[mask])
        mg,sg,_=stress.project(test,b)
        ok=mg[:,None]+sg[:,None]*np.sqrt(project(stress.L,g[mask]).scale2)*z[1]<=0.
        for k,(m,s) in enumerate((raw,transfer,(direct,sd*np.sqrt(link.j.scale2)))):
            vals=m[:,None]+s[:,None]*z[0]
            scores[k,ids]=gains(vals,ok,best)
            mu[k,ids]=vals.mean(axis=1)
    return dict(draws=scores[:2],mean=mu[:2],distance=np.zeros(len(pts)),p=np.ones(len(pts)),
                beta=beta,best=best),scores[2]


def run(seed,case):
    points=inputs(seed)
    known=[evaluate(x,case) for x in points[:12]]
    pred0=[forecast(known[:i]+known[i+1:],[p],seed+i+1000)[0] for i,p in enumerate(points[:12])]
    pool=[evaluate(x,case) for x in points[12:]]
    opt=min(r['objective'] for r in known+pool if r['feasible'])
    results=[]
    for m in METHODS:
        books={b:Ledger() for b in ('A','B')}
        for i,row in enumerate(known):
            update(m,books[row['design']['branch']],pred0[i],0,row)
        records=list(known)
        left=list(range(len(pool)))
        for step in range(13,19):
            pts=[points[12+i] for i in left]
            pred,direct=forecast(records,pts,seed+step)
            if m=='Direct':
                pred['draws'][1]=direct
            z=choice(m,books,pred,pts)
            j=z['chosen']
            b=pts[j]['branch']
            idx=left[j]
            r=pool[idx]
            before=pred['best']
            def val(i):
                return (before if before is not None else 1.)*realized(pool[left[i]],before)
            records.append(r)
            v=min((t['objective'] for t in records if t['feasible']),default=None)
            a,c=z['private'],z['transfer']
            line=dict(case=case,seed=seed,model=m,step=step,index=idx,km='truss',
                      feasible=int(r['feasible']),failed=0,branch=b,before=before,best=v,
                      local_truth=val(a),work_truth=val(c),value=val(j),private_index=left[a],
                      transfer_index=left[c],beta=pred['beta'][b],weight=z['w'][j],optimum=opt,
                      gap=v-opt if v is not None else None)
            if m in ('Gain','Energy','EI'):
                line.update(update(m,books[b],pred,j,r))
            results.append(line)
            left.pop(j)
    return results


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(int(sys.argv[2])) as executor:
        tasks=[executor.submit(run,s,c) for s in SEEDS for c in ('aligned','changed')]
        export(Path(sys.argv[1]),'truss',[r for f in tasks for r in f.result()])
