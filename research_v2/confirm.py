"""General paired confirmation runner. Requires explicit previously chosen seeds."""
from .run import manifest  # thread caps must be set before importing numpy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import os
from .flight import read, save, digest, initial, evaluate, solver, C10, c
from .altitude import job as high_job
from .profile import decide

CHOICES = ('S0','M0','S1','M1','P1','R1','K1','I1','Features','ARD','Network','MixedBO')


def trial(task):
    root,height,seed,m,start,stop=task
    folder=root/str(height)/str(seed)
    make_job=high_job if height==1000 else c.job
    if m=='init':
        x=initial(seed)[start-1]
        key=f'init_{start:02d}'
        return evaluate(folder/(key+'.json'),x,{},make_job(x,key))
    rows=[read(folder/f'init_{i:02d}.json')['row'] for i in range(1,13)]
    for i in range(13,stop+1):
        x,d=decide(m,rows,seed)
        key=f'{m}_{i:02d}'
        rows.append(evaluate(folder/(key+'.json'),x,d,make_job(x,key)))
    def best(n):
        return min((r['objective'] for r in rows[:n] if r['feasible']),default=None)
    early=[best(i) for i in range(13,25)] if stop>=24 else []
    return dict(seed=seed,height=height,method=m,budget=stop,J=best(stop),J12=best(12),
                early=sum(early)/12 if early and None not in early else None,
                first=next((i for i,r in enumerate(rows,1) if r['feasible']),None),
                active_ok=sum(r['feasible'] for r in rows[12:]),
                failed=sum(r['status']!='complete' for r in rows))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('solver',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--seeds',nargs='+',type=int,required=True)
    ap.add_argument('--heights',nargs='+',type=int,choices=(750,1000),default=[750,1000])
    ap.add_argument('--methods',nargs='+',choices=CHOICES,default=['S1','R1','M0','Network','ARD'])
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--until',type=int,choices=range(12,49),default=48)
    ap.add_argument('--plan',action='store_true')
    a=ap.parse_args()
    out=a.out.resolve()
    if (not __debug__ or out.is_relative_to(C10) or min(a.seeds)<0 or a.workers<1
            or any(len(v)!=len(set(v)) for v in [a.seeds,a.methods,a.heights])):
        ap.error('Enable assertions, protect C10, check worker count, seeds and duplicate tasks')
    meta=manifest(a.seeds,a.methods)
    for name in ('altitude.py','profile.py','confirm.py'):
        meta['source'][name]=digest((Path(__file__).parent/name).read_bytes())
    meta['heights']=a.heights
    cells=[(out,h,s) for s in a.seeds for h in a.heights]
    count=len(cells)*(12+(a.until-12)*len(a.methods))
    print('Planned flight evaluations through this checkpoint',count,flush=True)
    if a.plan:
        print(meta)
        return
    out.mkdir(parents=True,exist_ok=True)
    lock=out/'RUNNING.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        m=out/'manifest.json'
        if m.exists() and read(m)!=meta:
            raise ValueError('Incompatible run')
        save(m,meta)
        with ProcessPoolExecutor(a.workers,initializer=solver,initargs=(a.solver,)) as pool:
            init=[c0+('init',i,a.until) for c0 in cells for i in range(1,13)]
            list(pool.map(trial,init))
            runs=[c0+(arm,13,a.until) for c0 in cells for arm in a.methods]
            summary=list(pool.map(trial,runs))
        save(out/f'summary_{a.until:02d}.json',summary)
    finally:
        lock.unlink()


if __name__=='__main__':
    main()
