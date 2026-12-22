"""New-seed check, fixed before seeing any responses from this cohort.

Reuse the two synthetic missions and three deliberately different response functions.
All eight policies receive 12 common initial observations and 6 adaptive choices
out of 240 candidates, without replacement. Compare hit, then regret among successes.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from .pools import experiment, MECHANISMS, MISSIONS
from .flight import digest, save

METHODS = ('M0','M1','S1','R1','K1','P1','Network','ARD')
SEEDS = tuple(range(951000,959000,1000))


def recipes():
    return [(c,k,h,s,m) for c in MECHANISMS for k,h in MISSIONS for s in SEEDS for m in METHODS]


def call(recipe):
    return experiment(recipe,size=240,stop=18)


def protocol():
    files = ('validation.py','profile.py','policy.py','controls.py','pools.py','benchmark.py')
    return dict(hashes={f:digest((Path(__file__).parent/f).read_bytes()) for f in files},
                n=240,stop=18,methods=list(METHODS),seeds=list(SEEDS))


if __name__=='__main__':
    directory = Path(sys.argv[1])
    save(directory/'validation_meta.json',protocol())
    runs = []
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv)>2 else 3) as pool:
        for i,r in enumerate(pool.map(call,recipes()),1):
            runs.append(r)
            if i%32==0:
                print(i,len(recipes()),flush=True)
    assert protocol()==__import__('json').loads((directory/'validation_meta.json').read_bytes())
    save(directory/'validation.json',runs)
