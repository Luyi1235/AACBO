"""Optional decision-by-decision replay from raw histories, with no solver loaded."""
import os
for name in ('OMP','OPENBLAS','MKL','BLIS','NUMEXPR'):
    os.environ[name+'_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
from .flight import read
from .report import close
from .profile import decide


def replay(task):
    folder,seed,method,n,wait=task
    def get(m,i):
        path=folder/str(seed)/f'{m}_{i:02d}.json'
        until=time.monotonic()+wait
        while not path.exists() and time.monotonic()<until:
            time.sleep(2)
        return read(path)
    rows=[get('init',i)['row'] for i in range(1,13)]
    for i in range(13,n+1):
        d=get(method,i)
        x,info=decide(method,rows,seed)
        assert x==d['row']['design'],(seed,method,i)
        original=d['detail']
        if 'score' in info:
            close(info['score'],original['score'],1.e-7)
        if 'residual_rho' in info:
            close(info['residual_rho'],original['residual_rho'],1.e-7)
        for k,v in info.get('forecast',{}).items():
            prev=original['forecast'][k]
            if isinstance(v,float):
                close(v,prev,1.e-6)
            elif isinstance(v,list):
                for a,b in zip(v,prev,strict=True):
                    close(a,b)
            else:
                assert v==prev
        rows.append(d['row'])
    print('replayed',seed,method,n-12,flush=True)
    return n-12


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable checks')
    root=Path(sys.argv[1])
    workers=int(sys.argv[2]) if len(sys.argv)>2 else 2
    wait=float(sys.argv[3]) if len(sys.argv)>3 else 0.
    jobs=[]
    for group,n in [('controls',24),('C2',48),('extension',24),('altitude',18)]:
        folder=root/group
        meta=read(folder/'manifest.json')
        jobs.extend((folder,s,m,n,wait) for s in meta['seeds'] for m in meta['methods'])
    with ProcessPoolExecutor(workers) as pool:
        print('Total',sum(pool.map(replay,jobs)))
