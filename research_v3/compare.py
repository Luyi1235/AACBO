"""Standalone developer comparisons. Prefixes are checked and never overwritten."""
from research_v2.run import manifest
from research_v2.flight import initial, solver, read, save, evaluate, digest, C10, c
from research_v2.altitude import job as high_job
from research_v2.profile import decide as original
from .conditional import decide as conditioned
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys


def decision(m,rows,s):
    if m in ('C1','Flat'):
        return conditioned(m,rows,s)
    if m=='BoTorch':
        from .external import decide
        return decide(rows,s)
    return original(m,rows,s)


def run(task):
    folder,s,m,height,n=task
    rows=[read(folder/f'init_{i:02d}.json')['row'] for i in range(1,13)]
    job=c.job if height==750 else high_job
    for i in range(13,n+1):
        x,d=decision(m,rows,s)
        name=f'{m}_{i:02d}'
        rows.append(evaluate(folder/(name+'.json'),x,d,job(x,name)))
    return s,m


def main():
    _,base,source,root,workers,*arms=sys.argv
    out=Path(root).resolve()
    if not __debug__ or out.is_relative_to(C10) or out.is_relative_to(Path(source).resolve()):
        raise ValueError('Use separate directory, enable checks')
    out.mkdir(parents=True,exist_ok=True)
    meta=manifest([831000,832000],arms)
    for name in ['compare.py','conditional.py']+(['external.py'] if 'BoTorch' in arms else []):
        meta['source'][name]=digest((Path(__file__).parent/name).read_bytes())
    lock=out/'RUNNING.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        p=out/'manifest.json'
        if p.exists() and read(p)!=meta:
            raise ValueError('Mismatched protocol')
        save(p,meta)
        for s in meta['seeds']:
            folder=out/str(s)
            folder.mkdir(exist_ok=True)
            for i,x in enumerate(initial(s),1):
                name=f'init_{i:02d}.json'
                src=Path(source)/'C2'/str(s)/name
                assert read(src)['row']['design']==x
                if (folder/name).exists():
                    assert (folder/name).read_bytes()==src.read_bytes()
                else:
                    (folder/name).write_bytes(src.read_bytes())
        with ProcessPoolExecutor(int(workers),initializer=solver,initargs=(base,)) as pool:
            for result in pool.map(run,[(out/str(s),s,m,750,48) for s in meta['seeds'] for m in arms]):
                print(result,flush=True)
    finally:
        lock.unlink()


if __name__=='__main__':
    main()
