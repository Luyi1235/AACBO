"""One independent altitude-transfer smoke test. Keep the 750 m feature normalization."""
import os
for k in ('OMP','OPENBLAS','MKL','BLIS','NUMEXPR'):
    os.environ[k+'_NUM_THREADS']='1'
os.environ['MPLBACKEND']='Agg'
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
from .run import manifest
from .flight import c, C10, initial, solver, read, save, digest, evaluate
from .profile import decide

SEED=861000
ARMS=('S1','M0','P1','R1','Network','M1')
H=1000.


def meta():
    d=manifest([SEED],list(ARMS))
    for f in ('altitude.py','profile.py'):
        d['source'][f]=digest((Path(__file__).parent/f).read_bytes())
    return dict(d,height=H,stop=18)


def job(x,uid):
    j=c.job(x,uid)
    cruise=97000-H*sum(math.sqrt((x['speed']/w)**2-1) for w in (x['climb'],1.5))
    assert cruise>0
    j['legs']=c.segments(dict(j,height_m=H,km=102.,cruise_m=cruise))
    return j


def start(args):
    folder,i=args
    x=initial(SEED)[i-1]
    name=f'init_{i:02d}'
    evaluate(folder/(name+'.json'),x,{},job(x,name))


def run(args):
    folder,m=args
    rows=[read(folder/f'init_{i:02d}.json')['row'] for i in range(1,13)]
    for i in range(13,19):
        x,d=decide(m,rows,SEED)
        name=f'{m}_{i:02d}'
        rows.append(evaluate(folder/(name+'.json'),x,d,job(x,name)))
    return m


if __name__=='__main__':
    root=Path(sys.argv[2]).resolve()
    if root.is_relative_to(C10) or not __debug__:
        raise ValueError('Protect C10 and enable checks')
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'RUNNING.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        d=meta()
        p=root/'manifest.json'
        if p.exists() and read(p)!=d:
            raise ValueError('Mismatched run')
        save(p,d)
        folder=root/str(SEED)
        with ProcessPoolExecutor(6,initializer=solver,initargs=(sys.argv[1],)) as pool:
            list(pool.map(start,[(folder,i) for i in range(1,13)]))
            for arm in pool.map(run,[(folder,m) for m in ARMS]):
                print('DONE',arm,flush=True)
    finally:
        lock.unlink()
