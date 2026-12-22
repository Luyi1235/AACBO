"""Second-stage engineering screen. Equal verification cost for both C10 methods."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import zipfile
from .flight import C10, save, solver
from .trim import trimmed


def recommendations():
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        for seed in (714000,716000,722000):
            for m in ('AACBO','MixedBO'):
                options=[]
                for i in range(1,49):
                    p=f"seed_{seed}/{m if i>12 else 'init'}_{i:02d}.json"
                    d=json.loads(z.read(p))
                    if d['row']['feasible'] and d['result']['min_soc']>=.66:
                        options.append((d['row']['objective'],i,d))
                if not options:
                    raise ValueError('No reserve candidate')
                j,i,d=min(options)
                yield f'buffer_{seed}_{m}',i,d['row']['design'],j,d['result']['min_soc']


def verify(task):
    folder,case=task
    name,i,x,j,soc=case
    p=folder/(name+'.json')
    if not p.exists():
        d=trimmed(x,name)
        d.update(step=i,nominal_J=j,nominal_soc=soc)
        save(p,d)
    return name


if __name__=='__main__':
    with ProcessPoolExecutor(3,initializer=solver,initargs=(sys.argv[1],)) as pool:
        for name in pool.map(verify,[(Path(sys.argv[2]),t) for t in recommendations()]):
            print(name,flush=True)
