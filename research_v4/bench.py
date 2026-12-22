"""Offline search and counterfactual auditing with fully known, hidden pools."""
from pathlib import Path
import copy
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from .data import records
from .policy import MODES,initialize,choice,forecast,update,realized
from research_v2.report import export
from research_v2.pools import C_SEEDS


def best(rows):
    return min((r['objective'] for r in rows if r['feasible']),default=None)


def run(case,mission,s,kind,init,hidden,steps,books):
    rows=list(init)
    remain=list(range(len(hidden)))
    trace=[]
    for i in range(13,13+steps):
        pts=[hidden[k]['design'] for k in remain]
        pred=forecast(rows,pts,mission,kind,s+i)
        z=choice(kind,books,pred,pts)
        # All selection is over. Only now may the evaluator read the labels.
        j=z['chosen']
        index=remain[j]
        r=hidden[index]
        b=pts[j]['branch']
        threshold=pred['best']
        mult=1 if threshold is None else threshold
        def utility(i):
            return float(mult*realized(hidden[remain[i]],threshold))
        a,c=z['private'],z['transfer']
        record=dict(case=case,km=mission[0],height=mission[1],seed=s,model=kind,step=i,
                    index=index,branch=b,before=threshold,score=mult*z['scores'][j],
                    feasible=int(r['feasible']),failed=int(r['status']!='complete'),
                    value=utility(j),private_index=remain[a],transfer_index=remain[c],
                    local_truth=utility(a),work_truth=utility(c),weight=z['w'][j],
                    beta=pred['beta'].get(b),local_score=mult*z['base'][a],work_score=mult*z['shared'][c])
        if books is not None:
            for target,book in books.items():
                record['w_'+target]=book.weight
            diagnostics=update(kind,books[b],pred,j,r)
            if diagnostics is not None:
                record.update(diagnostics)
        rows.append(r)
        remain.pop(j)
        record['best']=best(rows)
        trace.append(record)
    return trace


def task(q):
    case,k,h,s,size,steps,models=q
    init,pool=records(case,k,h,s,size)
    assert len({tuple(sorted(r['design'].items())) for r in init+pool})==len(init)+len(pool)
    mission=(k,h)
    start={}
    if set(models)&{'Gain','Energy','EI'}:
        start.update(initialize(init,mission,s))
    if 'FullGate' in models:
        start.update(initialize(init,mission,s,'FullGate'))
    opt=best(init+pool)
    traces=[]
    for m in models:
        rows=run(case,mission,s,m,init,pool,steps,copy.deepcopy(start.get(m)))
        for r in rows:
            r['optimum']=opt
            r['gap']=None if r['best'] is None else r['best']-opt
        traces.extend(rows)
    return traces


def jobs(suite):
    if suite=='holdout':
        for s in range(1241000,1257000,1000):
            for k,h in ((94,600),(114,900)):
                for case in ('common','local','reverse','broken','shift'):
                    yield case,k,h,s,192,6,MODES
    elif suite=='dev':
        for s in (921000,922000,923000,924000):
            for k,h in ((94,600),(114,900)):
                for case in ('common','local','reverse','broken'):
                    yield case,k,h,s,160,6,MODES[:-1]
    elif suite=='archive':
        for s in C_SEEDS:
            yield 'archive',102,750,s,360,6,MODES[:-1]
    else:
        raise ValueError(suite)


def execute(tasks,workers,out,name):
    traces=[]
    with ProcessPoolExecutor(workers) as p:
        for i,a in enumerate(p.map(task,tasks),1):
            traces.extend(a)
            print(name,i,a[-1]['seed'],a[-1]['case'],flush=True)
    export(out,name,traces)


if __name__=='__main__':
    _,suite,out,n=sys.argv
    execute(jobs(suite),int(n),Path(out),suite)
