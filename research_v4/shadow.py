"""Identical histories for comparisons. Candidate ids refer to original pools."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from .analysis import read, groups
from .contrast import freeze, MODES
from .data import records
from . import truss
from .score import realized
from .bench import best
from research_v2.report import export


def problem(suite,case,km,h,s):
    if km=='truss':
        obs=[truss.evaluate(x,case) for x in truss.inputs(s)]
        return obs[:12],obs[12:],'truss'
    n=360 if case=='archive' else (160 if suite=='dev' else 192)
    a,b=records(case,int(km),int(h),s,n)
    return a,b,(int(km),int(h))


def task(job):
    suite,source=job
    row=source[0]
    case,km,h,s=row['case'],row['km'],row.get('height'),int(row['seed'])
    init,pool,mission=problem(suite,case,km,h,s)
    seen=list(init)
    left=list(range(len(pool)))
    out=[]
    for r in source:
        i=int(r['step'])
        pts=[pool[k]['design'] for k in left]
        moves,q=freeze(seen,pts,mission,s+i)
        b=best(seen)
        p,t=left[q['i']],left[q['j']]
        assert p==int(r['index'])==int(r['private_index'])
        assert t==int(r['transfer_index'])
        def gain(k):
            return float((b or 1.)*realized(pool[k],b))
        a,c=gain(p),gain(t)
        log=dict(suite=suite,case=case,km=km,seed=s,step=i,incumbent=b,
                 local=p,shared=t,same=int(pool[t]['design']['branch']==pool[p]['design']['branch']),
                 local_truth=a,work_truth=c,base_gap=q['base_gap'],shared_gap=q['shared_gap'])
        for name,z in moves.items():
            j=left[z['index']]
            log[name]=j
            log[name+'_gain']=gain(j)
            if name in ('Pair','Point','Contrast'):
                for f in ('lower','w0','w1'):
                    log[name+'_'+f]=z[f]
        out.append(log)
        seen.append(pool[p])
        left.remove(p)
    return out


def summary(raw):
    for (suite,case,),g in groups(raw,'suite','case').items():
        for sense in ('gain','cold'):
            rows=[x for x in g if bool(x['incumbent'])==(sense=='gain')]
            if not rows:
                continue
            for name in MODES:
                def score(r,m):
                    return float(r[m+'_gain'])
                def net(r):
                    return score(r,name)-score(r,'Local')
                def diff(r):
                    return score(r,'Work')-score(r,'Local')
                yield dict(suite=suite,case=case,kind=sense,method=name,n=len(rows),
                      switch=sum(r[name]!=r['Local'] for r in rows),
                      better=sum(net(r)>1.e-8 for r in rows),worse=sum(net(r)<-1.e-8 for r in rows),
                      saved=sum(diff(r)<-1.e-8 and net(r)>=-1.e-8 for r in rows),
                      kept=sum(diff(r)>1.e-8 and net(r)>=diff(r)-1.e-8 for r in rows),
                      gain=sum(max(0.,net(r)) for r in rows),loss=sum(max(0.,-net(r)) for r in rows),
                      net=sum(net(r) for r in rows))


def main(root,out,n):
    jobs=[]
    for suite in ('next','structure','history'):
        r=[x for x in read(root/(suite+'.csv')) if x['model']=='Local']
        jobs.extend((suite,x) for x in groups(r,'seed','case','km').values())
    with ProcessPoolExecutor(n) as p:
        raw=[r for seq in p.map(task,jobs) for r in seq]
    export(root,'shadow',raw)
    export(out,'fixed',list(summary(raw)))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
