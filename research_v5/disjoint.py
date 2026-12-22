"""Separate archived random pools. Cost and status are revealed only after each action."""
from pathlib import Path
import sys,zipfile,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from research_v2.flight import C10
from research_v2.pools import C_SEEDS
from research_v2.report import export
from .flight_operator import law,nested,choose_second,reading
from .value import gain


def records(seed):
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        def load(name,i):
            return json.loads(z.read(f'seed_{seed}/{name}_{i:02d}.json'))
        return [load('init',i) for i in range(1,13)],[load('Random',i) for i in range(13,49)]


def run(s):
    hist,pool=records(s)
    e,var=law(hist,[d['row']['design'] for d in pool])
    ei=gain(e.mean[:e.n],np.sqrt(e.cov.diagonal()[:e.n]),e.cap,e.best)
    data=[]
    for k,l in ((32,11),(48,15)):
        table=[nested(e,i,k,l) for i in range(e.n)]
        choices={u:int(np.argmax([d[u] for d in table])) for u in ('J','JW','JWS','readS')}
        choices.update(Greedy=int(ei.argmax()),UseJ=choices['J'],UseJW=choices['JW'])
        for name,x in choices.items():
            a=pool[x]['row']
            if a['status']=='complete':
                z=reading(pool[x])[:{'UseJ':1,'UseJW':2}.get(name,3)]
                y=choose_second(e,x,z,a['feasible'])
            else:
                scores=ei.copy()
                scores[x]=-np.inf
                y=int(scores.argmax())
            b=pool[y]['row']
            j=min([e.best]+[r['objective'] for r in (a,b) if r['feasible']])
            data.append(dict(seed=s,k=k,l=l,model=name,x=x,y=y,best=e.best,last=j,
                       feasible=int(a['feasible'])+int(b['feasible']),
                       failed=sum(r['status']!='complete' for r in (a,b)),**table[x]))
    return data


if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[2])) as proc:
        export(Path(sys.argv[1]),'disjoint',[u for q in proc.map(run,C_SEEDS) for u in q])
