"""Post-search verification only. No verification labels enter BO."""
from research_v2.run import manifest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import json
import time
from research_v2.flight import read, save, digest, solver, c
from research_v2.altitude import job as high_job
from research_v2.trim import trimmed

BASE=('S0','S1','M0','M1')
EXT=('P1','R1','ARD','Network','Features')
DEV=BASE+EXT+('Flat','C1','BoTorch')


def source_dir(root,s,m):
    if m in BASE:
        return root/'unpacked'/'C2'/str(s)
    if m in EXT:
        return root/'N48'/'750'/str(s)
    return root/('bo' if m=='BoTorch' else 'extra')/str(s)


def choices(folder,m):
    eligible=[]
    for i in range(1,49):
        d=read(folder/f"{'init' if i<=12 else m}_{i:02d}.json")
        if d['row']['feasible']:
            eligible.append((d['row']['objective'],i,d['row']['design'],d['result']['min_soc']))
    if not eligible:
        return []
    best=min(eligible)
    buffer=min((e for e in eligible if e[2]!=best[2] and e[3]>=.66),default=None)
    return [best]+([buffer] if buffer else [])


def validation_job(x,name,height):
    j=(c.job if height==750 else high_job)(x,name)
    j['grid']=[28,14]
    return j


def verify(task):
    directory,height,s,m,level,rec=task
    j,i,x,soc=rec
    name=f'{height}_{s}_{m}_{level}'
    path=directory/(name+'.json')
    job=validation_job(x,name,height)
    key=dict(height=height,seed=s,method=m,level=level,step=i,nominal_J=j,nominal_soc=soc)
    if path.exists():
        data=read(path)
        if data['job']!=job or data['source']!=key:
            raise ValueError(f'Wrong check record {path}')
    else:
        start=time.monotonic()
        with patch.object(c,'job',return_value=job):
            data=trimmed(x,name)
        data.update(source=key,seconds=time.monotonic()-start)
        save(path,data)
    return name


def dev_tasks(root,out,methods=DEV):
    for s in (831000,832000):
        for m in methods:
            folder=source_dir(root,s,m)
            for k,rec in enumerate(choices(folder,m)):
                yield out,750,s,m,k,rec


if __name__=='__main__':
    _,base,root,out,workers,*methods=sys.argv
    tasks=list(dev_tasks(Path(root),Path(out),methods or DEV))
    with ProcessPoolExecutor(int(workers),initializer=solver,initargs=(base,)) as pool:
        for name in pool.map(verify,tasks):
            print('Checked',name,flush=True)
