"""Same wing, mission and control schedule. A second pack is not a free evaluation."""
import json,zipfile
from hashlib import sha256
from pathlib import Path
import numpy as np
from research_v2.bundle import RAW
from experiment_c_20261218.c4_problem import CELLS


def components(d):
    total=induced=power=0.
    for leg in d['job']['legs']:
        s=d['result']['segments'][leg['tag']]
        weights=np.array(s['weights_s'])/3.6e6
        total+=leg['tas_mps']*(weights@s['drag_N'])
        induced+=leg['tas_mps']*(weights@s['induced_N'])
        power+=weights@s['power_W']
    return float(total),float(induced),float(power)


def project(source,design):
    row=source['row']
    for k in ('area','ar','taper','eta','twist','speed','climb'):
        if row['design'][k]!=design[k]:
            raise ValueError('Different geometry or mission kinematics')
    w,u,p=components(source)
    if abs(p-row['objective'])>1.e-6:
        raise ArithmeticError('Terminal quadrature mismatch')
    m=source['result']['kg']
    mass=row['airframe']+design['parallel']*120*1.42*CELLS[design['branch']][0]
    delta=(mass/m)**2-1.
    return dict(m=mass,from_W=w,induced=u,from_J=p,quadratic=w+u*delta,
                allquadratic=w*(1+delta),additive=p+u*delta,ratio=p*(1.+u*delta/w))


def archived():
    f=RAW/'physics.zip'
    if sha256(f.read_bytes()).hexdigest()!=json.loads((RAW/'index.json').read_text())['physics.zip']['sha256']:
        raise ValueError('Invalid source archive')
    with zipfile.ZipFile(f) as z:
        for g in range(3):
            raws=[json.loads(z.read(f'physics/pair_{g}_{p}_{b}.json'))
                  for p in (125,150,175) for b in ('lfp','nmc')]
            for i,d in enumerate(raws):
                for j,e in enumerate(raws):
                    if i==j:
                        continue
                    r=project(d,e['row']['design'])
                    if abs(e['result']['kg']-r['m'])>1.e-8:
                        raise ValueError('Pack reconstruction')
                    w,u,p=components(e)
                    yield dict(group=g,source=i,target=j,mass_change=int(i//2!=j//2),
                         branch_change=int(i%2!=j%2),W=w,J=p,**r)


if __name__=='__main__':
    from research_v2.report import export
    import sys
    rr=list(archived())
    export(Path(sys.argv[1]),'transport',rr)
    for k in ['from_W','allquadratic','quadratic','from_J','additive','ratio']:
        err=np.array([abs(r[k]-r['J' if k in ('from_J','additive','ratio') else 'W']) for r in rr if r['mass_change']])
        print(k,len(err),err.mean(),np.median(err),max(err))
