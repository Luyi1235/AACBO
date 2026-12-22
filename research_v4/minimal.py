"""Post-hoc, two one-factor ablations of the simplest gate. No new seeds."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from . import third, follow, policy, truss, bench
from .margin import intervals, choose
from .shadow import problem
from .risk import split
from research_v2.report import export


def decide(rows,pts,mission,seed,method):
    if method=='BinaryJ':
        a,c,d,bands=follow.scores(rows,pts,mission,seed,True)
    elif method=='BinarySplit':
        f,links,post,z,_=third.inputs(rows,pts,mission,seed)
        bands=intervals(links)
        a=f['draws'][0].mean(axis=1)*f['p']
        c=np.empty_like(a)
        for b,link in links.items():
            model=split(link)
            ids=[i for i,p in enumerate(pts) if p['branch']==b]
            for k in range(0,len(ids),64):
                idx=ids[k:k+64]
                x=[pts[i] for i in idx]
                if post is not None:
                    gain=policy.forward(post,x,model,f['best'],'Work')[1][0]
                else:
                    from scipy.special import ndtri
                    from scipy.stats import qmc
                    z2=ndtri(qmc.Sobol(2,scramble=True,seed=seed).random_base2(7)).T[1]
                    test=np.array([p['z'] for p in x])
                    mu,sd=model.predict(test)[1]
                    g=np.array([r['stress'] for r in rows if r['design']['branch']==b])
                    t=link.target
                    gp=truss.gp(t.x,t.labels,g)
                    m,s,_=gp.project(test,b)
                    ok=m[:,None]+s[:,None]*np.sqrt(truss.project(gp.L,g).scale2)*z2<=0.
                    gain=truss.gains(mu[:,None]+sd[:,None]*z,ok,f['best'])
                c[idx]=f['p'][idx]*gain.mean(axis=1)
        d=f['distance']
    else:
        raise ValueError(method)
    return choose(a,c,[x['branch'] for x in pts],bands,d,'Binary')


def task(q):
    case,km,h,s=q
    init,pool,mission=problem('third',case,km,h,s)
    out=[]
    opt=bench.best(init+pool)
    for m in ('BinaryJ','BinarySplit'):
        rows=list(init)
        left=list(range(len(pool)))
        for step in range(13,19):
            z=decide(rows,[pool[i]['design'] for i in left],mission,s+step,m)
            before=bench.best(rows)
            x,p,t=(left[z[key]] for key in ('chosen','private','transfer'))
            def val(i):
                return float((before or 1.)*policy.realized(pool[i],before))
            r=pool[x]
            rows.append(r)
            after=bench.best(rows)
            w=z['w'][z['chosen']]
            out.append(dict(case=case,km=km,height=h,seed=s,model=m,step=step,index=x,
                  branch=r['design']['branch'],before=before,best=after,optimum=opt,
                  gap=after-opt if after is not None else None,feasible=int(r['feasible']),
                  failed=int(r['status']!='complete'),value=val(x),private_index=p,
                  transfer_index=t,local_truth=val(p),work_truth=val(t),weight=int(w>.5),projection=w))
            left.remove(x)
    return out


def jobs():
    return [q for name in ('third','bars','reuse') for q in third.jobs(name)]


if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[2])) as p:
        out=[]
        for i,t in enumerate(p.map(task,jobs()),1):
            out+=t
            print(i,flush=True)
        export(Path(sys.argv[1]),'minimal',out)
