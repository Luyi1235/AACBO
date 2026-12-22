from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from research_v4.bench import best
from research_v4 import simple,truss
from research_v4.minimal import decide
from research_v2.report import export
from research_v2.pools import C_SEEDS
from .problems import problem
from .decision import plan,second



def old(rows,pts,mission,seed):
    if mission=='truss':
        return decide(rows,pts,mission,seed,'BinarySplit')['chosen']
    return simple.propose(rows,pts,mission,seed)[0]


def test(job,power=4,order=7,count=12,prior=.5,controls=True):
    case,km,h,s,paired=job
    hist,pool,mission=problem(job)
    pts=[r['design'] for r in pool]
    moves,law,laws,tab,ei,pairs=plan(hist,pts,mission,s+13,power,order,count,prior,controls)
    if controls:
        moves['V4']=old(hist,pts,mission,s+13)
    meta=dict(case=case,km=km,seed=s,paired=int(paired),initial=best(hist),prior=law.prob[0],
              targets=len(pts),partners=len(pairs))
    out=[]
    for name,x in moves.items():
        chosen=laws.get(name,law)
        if name=='V4':
            left=[i for i in range(len(pts)) if i!=x]
            y=left[old(hist+[pool[x]],[pts[i] for i in left],mission,s+14)]
            px=None
        else:
            y,px=second(chosen,x,pool[x],name!='Hidden')
        # Counterfactual choices for diagnosis, fixed before reading either response.
        y0,p0=second(law,x,pool[x],False)
        y1,p1=second(law,x,pool[x],True)
        def outcome(i):
            return best(hist+[pool[x],pool[i]])
        a,b=pool[x],pool[y]
        rec=dict(meta,model=name,x=x,y=y,mate=int(x in pairs),selected_prob=px,after_J=p0,after_W=p1,
          first_best=best(hist+[a]),last=outcome(y),active=int(a['feasible'])+int(b['feasible']),
          failed=int(a['status']!='complete')+int(b['status']!='complete'),y0=y0,y1=y1,
          last0=outcome(y0),last1=outcome(y1),ei=ei[x],opt=best(hist+pool))
        rec.update(tab.get(x,{}))
        out.append(rec)
    log=[dict(meta,x=k,ei=ei[k],mate=int(k in pairs),**t) for k,t in tab.items()]
    return out,log


def jobs(suite):
    if suite=='dev':
        return [(c,94,600,s,True) for s in range(921000,925000,1000)
                for c in ('common','reverse','broken','shift')]+[(c,'bars',0,s,True)
                for s in range(1450000,1454000,1000) for c in ('aligned','changed')]
    if suite=='air':
        return [(c,k,h,s,p) for s in range(1911000,1927000,1000)
                for k,h in ((94,600),(114,900)) for c in ('common','reverse','broken','shift')
                for p in (True,False)]
    if suite=='bars':
        return [(c,'bars',0,s,p) for s in range(1951000,1983000,1000)
                for c in ('aligned','changed') for p in (True,False)]
    if suite=='archive':
        return [('archive',102,750,s,False) for s in C_SEEDS]
    raise ValueError(suite)


def run(suite,out,n):
    rows,actions=[],[]
    with ProcessPoolExecutor(n) as pool:
        for i,(r,a) in enumerate(pool.map(test,jobs(suite)),1):
            rows+=r
            actions+=a
            if i%10==0:
                print(suite,i,flush=True)
    export(out,suite,rows)
    export(out,suite+'_actions',actions)


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
