"""A second independent synthetic cohort after seeing the first Gain failures."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from research_v2.report import export
from research_v2.pools import C_SEEDS
from . import bench, truss
from .data import records
from .bridge import graph,bridges,Bridge
from .policy import forecast,initialize,realized
from .margin import intervals,choose
import numpy as np

VARIANTS=('Press','Margin','Binary','PressJ','MarginJ')
COMMON=('Local','Work','Direct','Half','Energy','Gain')
AIR=COMMON+('S1','P1','Network')


def scores(rows,points,mission,seed,direct):
    if mission=='truss':
        f,y=truss.forecast(rows,points,seed)
        if direct:
            f['draws'][1]=y
        x=np.array([r['design']['z'] for r in rows])
        j,w=(np.array([r[k] for r in rows]) for k in ('objective','work'))
        b=np.asarray([r['design']['branch'] for r in rows])
        all_model=truss.gp(x,b,j)
        links={k:Bridge(all_model,truss.gp(x[b==k],b[b==k],j[b==k]),k,w,j) for k in ('A','B')}
    else:
        f=forecast(rows,points,mission,'Direct' if direct else 'Work',seed)
        post,_=graph(rows,mission,'S1',128,seed)
        links=bridges(post,rows)
    a,c=f['draws'].mean(axis=2)*f['p']
    return a,c,f['distance'],intervals(links,direct=direct)


def variants(q,init,pool,methods):
    case,km,h,s=q
    mission='truss' if km=='truss' else (km,h)
    optimum=bench.best(init+pool)
    # Cache by exactly matched, ordered observations. No responses enter the key.
    cache={}
    result=[]
    for m in methods:
        hist=[]
        left=list(range(len(pool)))
        rows=list(init)
        direct=m.endswith('J')
        for i in range(13,19):
            key=(direct,tuple(hist))
            pts=[pool[k]['design'] for k in left]
            if key not in cache:
                cache[key]=scores(rows,pts,mission,s+i,direct)
            a,c,d,bands=cache[key]
            z=choose(a,c,[x['branch'] for x in pts],bands,d,m)
            x,p,t=z['chosen'],z['private'],z['transfer']
            before=bench.best(rows)
            scale=1. if before is None else before
            # Read labels only after the three actions have been fixed.
            def val(j):
                return scale*realized(pool[left[j]],before)
            idx=left[x]
            r=pool[idx]
            rows.append(r)
            after=bench.best(rows)
            result.append(dict(case=case,km=km,height=h,seed=s,model=m,step=i,index=idx,
                  branch=r['design']['branch'],before=before,best=after,optimum=optimum,
                  gap=after-optimum if after is not None else None,feasible=int(r['feasible']),
                  failed=int(r['status']!='complete'),value=val(x),private_index=left[p],
                  transfer_index=left[t],local_truth=val(p),work_truth=val(t),weight=z['w'][x],
                  lo=z['lo'][x],hi=z['hi'][x],ref_branch=pts[p]['branch'],
                  floor=scale*z['floor'][x],best_floor=scale*max(z['floor']),
                  changed=int(x!=p)))
            hist.append(idx)
            left.pop(x)
    return result


def task(q):
    case,km,h,s=q
    if km=='truss':
        xs=truss.inputs(s)
        obs=[truss.evaluate(x,case) for x in xs]
        baseline=[r for r in truss.run(s,case) if r['model'] in COMMON]
        return baseline+variants(q,obs[:12],obs[12:],VARIANTS)
    size=360 if case=='archive' else 192
    init,pool=records(case,km,h,s,size)
    baseline=bench.task((case,km,h,s,size,6,AIR))
    return baseline+variants(q,init,pool,VARIANTS)


def jobs(suite):
    if suite=='next':
        return [(c,k,h,s) for s in range(1511000,1527000,1000)
                for k,h in ((94,600),(114,900))
                for c in ('common','local','reverse','broken','shift')]
    if suite=='structure':
        return [(c,'truss',0,s) for s in range(1560000,1592000,1000) for c in ('aligned','changed')]
    if suite=='history':
        return [('archive',102,750,s) for s in C_SEEDS]
    raise ValueError(suite)


if __name__=='__main__':
    _,suite,out,n=sys.argv
    with ProcessPoolExecutor(int(n)) as p:
        result=[]
        for i,t in enumerate(p.map(task,jobs(suite)),1):
            result.extend(t)
            print(suite,i,flush=True)
        export(Path(out),suite,result)
