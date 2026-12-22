"""Offline use of a donor discrepancy model. Only the evaluator knows pool labels."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from research_v2.report import export
from research_v2.pools import C_SEEDS
from . import bench, policy, truss, follow
from .shadow import problem
from .bridge import graph, bridges, Bridge
from .risk import Risk, switch, split, gradient

BASE=('Local','Work','Direct','Energy','S1','P1','Network')
NEW=('Trace','Mean','Decision','Corrected','Split')
OLD=('Press','Margin','Binary')


def inputs(rows,pts,mission,seed):
    if mission=='truss':
        f,_=truss.forecast(rows,pts,seed)
        x=np.array([r['design']['z'] for r in rows])
        j,w=(np.array([r[k] for r in rows]) for k in ('objective','work'))
        b=np.array([r['design']['branch'] for r in rows])
        p=truss.gp(x,b,j)
        links={k:Bridge(p,truss.gp(x[b==k],b[b==k],j[b==k]),k,w,j) for k in sorted(set(b))}
        def features(x):
            return np.repeat([x['z']],128,axis=0)
        z=ndtri(qmc.Sobol(2,scramble=True,seed=seed).random_base2(7)).T[0]
        return f,links,None,z,features
    f=policy.forecast(rows,pts,mission,'Work',seed)
    post,_=graph(rows,mission,'S1',128,seed)
    def features(x):
        y=post.sample([x])
        return np.column_stack([y[k][0] for k in post.graph.specs['terminal'].parents])
    return f,bridges(post,rows),post,post.z['terminal'],features


def alternative(name,rows,pts,post,f,links,seed):
    """Compare two explicit physical GP constructions at the same cost in draws."""
    score=np.empty(len(pts))
    for b,link in links.items():
        ids=[i for i,x in enumerate(pts) if x['branch']==b]
        model=split(link) if name=='Split' else Risk(link).coherent()
        for k in range(0,len(ids),64):
            idx=ids[k:k+64]
            x=[pts[i] for i in idx]
            if post is not None:
                gain=policy.forward(post,x,model,f['best'],'Work')[1][0]
            else:
                z=ndtri(qmc.Sobol(2,scramble=True,seed=seed).random_base2(7)).T
                test=np.array([t['z'] for t in x])
                mu,sd=model.predict(test)[1]
                valid=[r for r in rows if r['design']['branch']==b]
                g=np.array([r['stress'] for r in valid])
                gp=truss.gp(link.target.x,link.target.labels,g)
                m,s,_=gp.project(test,b)
                ok=m[:,None]+s[:,None]*np.sqrt(truss.project(gp.L,g).scale2)*z[1]<=0.
                gain=truss.gains(mu[:,None]+sd[:,None]*z[0],ok,f['best'])
            score[idx]=f['p'][idx]*gain.mean(axis=1)
    return int(np.lexsort((f['distance'],score))[-1])


def score(rows,pts,mission,seed,mode):
    f,links,post,z,features=inputs(rows,pts,mission,seed)
    a,c=f['draws'].mean(axis=2)*f['p']
    b=[x['branch'] for x in pts]
    def pick(score):
        return int(np.lexsort((f['distance'],score))[-1])
    i,j=pick(a),pick(c)
    base=dict(private=i,transfer=j,gap0=a[i]-a[j],gap1=c[j]-c[i])
    if mode in ('Split','Corrected'):
        idx=alternative(mode,rows,pts,post,f,links,seed)
        return dict(base,chosen=idx,weight=1.)
    risks={k:Risk(links[k]) for k in sorted({b[i],b[j]})}
    if mode=='Trace':
        terms=np.sum([v.terms() for v in risks.values()],axis=0)
    elif mode in ('Mean','Decision'):
        hs={k:np.zeros(v.donor.sum()) for k,v in risks.items()}
        for sign,t in ((1,j),(-1,i)):
            r=risks[b[t]]
            X=features(pts[t])
            if mode=='Decision':
                sd=r.link.predict(X)[1][1]
                g=gradient(z,sd,f['draws'][1,t],f['p'][t])
            else:
                g=np.ones(len(X))/len(X)
            hs[b[t]]+=sign*r.influence(X,g)
        terms=np.sum([v.terms(hs[k]) for k,v in risks.items()],axis=0)
    else:
        raise ValueError(mode)
    return dict(base,**switch(a,c,i,j,terms))


def variants(q,init,pool,mission):
    case,km,h,s=q
    out=[]
    opt=bench.best(init+pool)
    for m in NEW:
        rows=list(init)
        left=list(range(len(pool)))
        for step in range(13,19):
            z=score(rows,[pool[k]['design'] for k in left],mission,s+step,m)
            before=bench.best(rows)
            x,p,t=(left[z.pop(key)] for key in ('chosen','private','transfer'))
            def val(i):
                return float((before or 1.)*policy.realized(pool[i],before))
            r=pool[x]
            rows.append(r)
            after=bench.best(rows)
            out.append(dict(case=case,km=km,height=h,seed=s,model=m,step=step,index=x,
                  branch=r['design']['branch'],before=before,best=after,optimum=opt,
                  gap=after-opt if after is not None else None,feasible=int(r['feasible']),
                  failed=int(r['status']!='complete'),value=val(x),private_index=p,
                  transfer_index=t,local_truth=val(p),work_truth=val(t),**z))
            left.remove(x)
    return out


def task(q):
    case,km,h,s=q
    init,pool,mission=problem('third',case,km,h,s)
    if km=='truss':
        baseline=[r for r in truss.run(s,case) if r['model'] in BASE]
    else:
        baseline=bench.task((case,km,h,s,len(pool),6,BASE))
    return baseline+follow.variants(q,init,pool,OLD)+variants(q,init,pool,mission)


def jobs(suite):
    if suite=='third':
        return [(c,k,h,s) for s in range(1611000,1627000,1000)
                for k,h in ((94,600),(114,900)) for c in ('common','local','reverse','broken','shift')]
    if suite=='bars':
        return [(c,'truss',0,s) for s in range(1660000,1692000,1000) for c in ('aligned','changed')]
    if suite=='reuse':
        return [('archive',102,750,s) for s in C_SEEDS]
    raise ValueError(suite)


if __name__=='__main__':
    _,suite,out,n=sys.argv
    with ProcessPoolExecutor(int(n)) as executor:
        result=[]
        for i,part in enumerate(executor.map(task,jobs(suite)),1):
            result+=part
            print(suite,i,flush=True)
        export(Path(out),suite,result)
