"""Entire finite pools generated from coordinates before any outcomes are read."""
from random import Random
import numpy as np
from research_v2.benchmark import inputs
from research_v2.flight import initial
from research_v4.data import archive
from research_v4.stress import flight
from research_v4 import truss
from experiment_c_20261218.c4_problem import CELLS,LEVELS


def mate(x):
    b=x['branch']
    if b in ('A','B'):
        return dict(x,branch='B' if b=='A' else 'A')
    other='lfp' if b=='nmc' else 'nmc'
    p=x['parallel']*CELLS[b][0]/CELLS[other][0]
    if round(p) not in LEVELS[other] or abs(round(p)-p)>1.e-8:
        return None
    return dict(x,branch=other,parallel=round(p))


def coordinates(seed,struct=False,pairs=True):
    if struct:
        d=truss.inputs(seed)
        init,pool=d[:12],d[12:76]
        ids=range(6)
    else:
        init,pool=initial(seed),inputs(seed+100,64)
        ids=[]
        if pairs:
            for b,levels in [('nmc',(125,150,175)),('lfp',(200,240,280))]:
                keep=[i for i,x in enumerate(init) if x['branch']==b][:3]
                for i,v in zip(keep,levels,strict=True):
                    init[i]=dict(init[i],parallel=v)
                    ids.append(i)
    if pairs:
        pool=pool[:58]+[mate(init[i]) for i in ids]
        Random(seed+101).shuffle(pool)
    assert len({tuple(sorted(x.items())) for x in init+pool})==76
    return init,pool


def problem(job):
    case,km,h,s,paired=job
    if case=='archive':
        a,b=archive(s)
        return a,b,(102,750)
    struct=km=='bars'
    init,pool=coordinates(s,struct,paired)
    def trial(x):
        return truss.evaluate(x,case) if struct else flight(x,km,h,case)
    return list(map(trial,init)),list(map(trial,pool)),('truss' if struct else (km,h))


def paired_indices(rows,points):
    mates=[mate(r['design']) for r in rows if r['status']=='complete']
    return [i for i,x in enumerate(points) if x in mates]
