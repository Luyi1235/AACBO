from collections import defaultdict
import csv,json,zipfile,sys
from pathlib import Path
import numpy as np
from .trace import polar,components
from research_v2.flight import C10
from research_v2.report import export
from research_v2.bundle import RAW
from experiment_c_20261218.c4_problem import BOUNDS

MODELS=['work0','ind','level1','level2','match1','match2']


def sources():
    yield 'design',RAW/'physics.zip'
    yield 'C10',C10/'AACBO_C10_raw.zip'
    for f in sorted(RAW.glob('*.zip')):
        if f.stem.startswith(('C2_','controls_','extension_')):
            yield 'pilots',f
    for f in sorted((RAW.parents[2]/'research_v3/results/raw').glob('83*.zip')):
        yield 'pilots',f


def families():
    records=defaultdict(dict)
    for name,p in sources():
        with zipfile.ZipFile(p) as z:
            for s in sorted(z.namelist()):
                if not s.endswith('.json') or (name=='design' and '/pair_' not in s):
                    continue
                a=json.loads(z.read(s))
                if 'row' not in a or a['row']['status']!='complete':
                    continue
                j=a['job']
                if (j['grid']!=[20,10] or j['points']!=9 or len(j['legs'])!=4 or
                    abs(j['legs'][-1]['x_end_m']-102000)>.01 or j['legs'][0]['end_m']!=750.):
                    continue
                x=a['row']['design']
                g=tuple(x[k] for k in BOUNDS)
                records[name,g].setdefault((x['branch'],x['parallel']),(p.name,s,a))
    return [(name,g,list(v.values())) for (name,g),v in records.items() if len(v)>1]


def measure():
    data=[]
    for n,(name,g,raw) in enumerate(families()):
        for i,(p,s,a) in enumerate(raw):
            for j,(q,t,b) in enumerate(raw):
                if i==j or abs(a['result']['kg']-b['result']['kg'])<1.e-7:
                    continue
                w,_,energy=components(b)
                for noise in (0.,1.e-7,1.e-6,1.e-5):
                    r=polar(a,b['row']['design'],noise,2017000+100*n+i)
                    if abs(r['M']-b['result']['kg'])>1.e-5:
                        raise ValueError('Non-pack mass differs')
                    data.append(dict(collection=name,group=n,source=p+'/'+s,target=q+'/'+t,
                        cross=int(a['job']['branch']!=b['job']['branch']),from_mass=a['result']['kg'],
                        W=w,J=energy,noise=noise,**r))
    return data


def summarise(data):
    groups=defaultdict(list)
    for r in data:
        groups[r['collection'],r['noise']].append(r)
    for (family,eps),records in groups.items():
        for method in MODELS:
            for objective in ('W','J'):
                key=method if objective=='W' else 'energy0' if method=='work0' else method+'_J'
                error=defaultdict(list)
                for r in records:
                    pred=(r[key] if key in r else r['energy0']*r[method]/r['work0'])
                    error[r['group']].append(abs(pred-r[objective]))
                g=[np.mean(v) for v in error.values()]
                yield dict(collection=family,noise=eps,method=method,objective=objective,
                         pairs=len(records),groups=len(g),mae=np.mean(g),median_group=np.median(g),
                         maximum=max(max(v) for v in error.values()))


if __name__=='__main__':
    d=measure()
    export(Path(sys.argv[1]),'audit',d)
    export(Path(sys.argv[1]),'field',list(summarise(d)))
