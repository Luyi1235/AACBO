"""Repeat the same quadrature comparisons with more nodes and independent scrambles."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from research_v2.report import export
from .problems import problem
from .study import jobs
from .decision import plan,second


def run(job):
    case,k,h,s,b=job
    history,pool,m=problem(job)
    pts=[x['design'] for x in pool]
    out=[]
    for label,power,order,delta in [('base',4,7,0),('fine',6,11,310),('repeat',6,11,771)]:
        moves,law,_,tab,_,_=plan(history,pts,m,s+13+delta,power,order,controls=False)
        r=dict(case=case,km=k,seed=s,paired=int(b),grid=label,prior=law.prob[0])
        for name in ('Full','Ordinary','Regime','EI'):
            x=moves[name]
            y,_=second(law,x,pool[x])
            value=min((a['objective'] for a in history+[pool[x],pool[y]] if a['feasible']),default=None)
            r.update({name:x,name+'_y':y,name+'_J':value})
        r.update(advantage=tab[r['Full']]['full']-tab[r['Ordinary']]['full'],
                 option=tab[r['Full']]['option'],drift=tab[r['Full']]['drift'])
        out.append(r)
    return out


if __name__=='__main__':
    tasks=[q for suite in ('air','bars') for q in jobs(suite) if q[-1]]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        logs=[]
        for i,g in enumerate(pool.map(run,tasks),1):
            logs.extend(g)
            if i%16==0:
                print(i,flush=True)
        export(Path(sys.argv[1]),'sensitivity',logs)
