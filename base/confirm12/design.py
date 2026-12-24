"""A 12-panel blind verification of V12 sharing. Only design variables here."""
from pathlib import Path
from random import Random
from experiment_c_20261218 import c4_problem as c
from research_v2.flight import read,save
HERE=Path(__file__).resolve().parent
SEEDS=tuple(range(126401,126413))
ARMS=('Port','All','Tied','Pair','State','Fixed','Graph','Robust')
LABELS='status feasible kg J soc throttle'.split()
def panel(seed):
    # Stratify continuous controls. Both chemistry options use the same planform.
    rng=Random(seed)
    def lhs(lo,hi,n=8):
        a=[lo+(hi-lo)*(i+rng.random())/n for i in range(n)]
        rng.shuffle(a)
        return a
    columns=[lhs(a,b) for a,b in c.BOUNDS.values()]
    free=list(zip(*[[c.LEVELS[b][int(z)] for z in lhs(0,len(c.LEVELS[b]),5)] for b in ('nmc','lfp')]))
    pack=[(150,240),free[0],(125,200),(175,280),*free[1:]]
    rows=[]
    for j,values in enumerate(zip(*columns)):
        area,ar,taper,eta,twist,speed,climb=values
        for w in range(3):
            for k,b in enumerate(('nmc','lfp')):
                x=dict(branch=b,parallel=pack[j][k],area=area,ar=ar,taper=taper if w else 1.,
                    eta=eta if w==2 else 0.,twist=twist,speed=speed,climb=climb)
                c.job(x,'legal')
                rows.append(x)
    assert len(set(tuple(r.values()) for r in rows))==48
    return rows
def produce():
    return {str(s):panel(s) for s in SEEDS}
def anchors():
    return read(HERE/'anchors.json')
def matrix():
    return read(HERE/'inputs.json')
def prefix(seed,i):
    return f'p{seed}_{i:02d}'
def init(mask):
    # Order of bits is rectangular, trapezoidal, kinked. 1 indicates LFP.
    bits=[int(k) for k in f'{mask:03b}']
    return [j*6+2*w+b for j in range(2) for w,b in enumerate(bits)]
if __name__=='__main__':save(HERE/'inputs.json',produce())
