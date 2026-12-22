"""Reader isolates responses from the actual candidate scorer."""
from functools import lru_cache
import json,zipfile
import numpy as np
from research_v2.flight import C10,initial
from research_v2.benchmark import inputs,simulate


def integrate(d):
    job=d['job']
    legs=d['result']['segments']
    return float(sum(l['tas_mps']*np.dot(legs[l['tag']]['drag_N'],legs[l['tag']]['weights_s'])
                     for l in job['legs'])/3.6e6)


def record(d):
    r=d['row']
    return dict(r,work=integrate(d) if r['status']=='complete' else None)


@lru_cache(maxsize=10)
def archive(s):
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        def load(seed,m,i):
            return record(json.loads(z.read(f'seed_{seed}/{m}_{i:02d}.json')))
        from research_v2.pools import C_SEEDS
        return ([load(s,'init',i) for i in range(1,13)],
                [load(k,'Random',i) for k in C_SEEDS for i in range(13,49)])


def analytic(x,km,h,case):
    # Same synthetic simulator, with an extra readout of integrated drag work.
    # 'broken' introduces a branch-dependent aerodynamic term into both work and energy.
    from .stress import flight
    return flight(x,km,h,case)


@lru_cache(maxsize=3)
def records(case,km,h,s,n):
    if case=='archive':
        return archive(s)
    def get(x):
        return analytic(x,km,h,case)
    return list(map(get,initial(s))),list(map(get,inputs(s+100,n)))
