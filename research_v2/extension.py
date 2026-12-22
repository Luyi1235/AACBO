"""Post hoc N24 comparison. Reuse only the initial designs of the primary run."""
import os
for k in ('OMP','OPENBLAS','MKL','BLIS','NUMEXPR'):
    os.environ[k+'_NUM_THREADS']='1'
os.environ['MPLBACKEND']='Agg'

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from .flight import digest, save, read, initial, solver, evaluate
from .run import manifest
from .profile import decide


def meta():
    d = manifest([831000,832000],['R1','P1'])
    for name in ('profile.py','extension.py'):
        d['source'][name]=digest((Path(__file__).parent/name).read_bytes())
    return d


def run(task):
    out,s,m=task
    rows=[read(out/str(s)/f'init_{i:02d}.json')['row'] for i in range(1,13)]
    for i in range(13,25):
        x,detail=decide(m,rows,s)
        rows.append(evaluate(out/str(s)/f'{m}_{i:02d}.json',x,detail))
    return s,m


def main():
    _,root,source,destination=sys.argv
    out=Path(destination)
    out.mkdir(parents=True,exist_ok=True)
    lock=out/'RUNNING.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        d=meta()
        path=out/'manifest.json'
        if path.exists() and read(path)!=d:
            raise ValueError('Incompatible source, protocol or runtime')
        save(path,d)
        for s in d['seeds']:
            for i,x in enumerate(initial(s),1):
                p=Path(str(s))/f'init_{i:02d}.json'
                raw=(Path(source)/p).read_bytes()
                assert read(Path(source)/p)['row']['design']==x
                f=out/p
                if f.exists():
                    assert f.read_bytes()==raw
                else:
                    f.parent.mkdir(parents=True,exist_ok=True)
                    f.write_bytes(raw)
        with ProcessPoolExecutor(4,initializer=solver,initargs=(root,)) as pool:
            for a in pool.map(run,[(out,s,m) for s in d['seeds'] for m in d['methods']]):
                print(a,flush=True)
    finally:
        lock.unlink()


if __name__=='__main__':
    main()
