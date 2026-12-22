"""Could *any* precision of the proposed slope observation justify a new first design?

Preserve the fitted history and J,W. Only the prospective slope error is removed.
We bound the best possible gain from anticipating the extra signal, not from using it.
"""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .bounds import Envelope
from .disjoint import records,C_SEEDS
from .field import families
from .flight_operator import law
from research_v2.report import export


def noiseless(e,var):
    if var<0 or not np.isfinite(var):
        raise ValueError('Invalid prospective noise')
    C=e.cov.copy()
    idx=np.arange(2*e.n,3*e.n)
    C[idx,idx]-=var
    return e._replace(cov=C)


def screen(e,var,k=48,l=15,limit=512):
    """Enclose max_{i != j} Q_perfect(i) - Q_ordinary(j) with j ordinary-optimal.

    At fixed J,W quadrature. Exact same nonnegative weights at every precision.
    A strictly negative upper end precludes a switch. A positive lower end
    is attainable if the best challenger gets perfect data and j gets none.
    """
    if e.n<2 or limit<4:
        raise ValueError('Need two designs and a valid subdivision limit')
    oracle=noiseless(e,var)
    base=np.array([Envelope(oracle,i,k,l).base for i in range(e.n)])
    j=int(base.argmax())
    threshold=base[j]
    challenger=np.delete(np.arange(e.n),j)
    rows=[]
    for i in challenger:
        env=Envelope(oracle,i,k,l)
        n=4
        low,high=env.base,np.inf
        while True:
            a,b=env.interval(n)
            low,high=max(low,a),min(high,b)
            if low>high+1.e-9:
                raise ArithmeticError('Empty enclosure')
            if low>threshold or high<threshold or 2*n>limit:
                break
            n*=2
        rows.append(dict(ordinary=j,q0=threshold,x=int(i),base=base[i],bins=n,
                         lower=low,upper=high))
    return rows


def summary(rows):
    j,q=rows[0]['ordinary'],rows[0]['q0']
    lo=max(r['lower'] for r in rows)-q
    hi=max(r['upper'] for r in rows)-q
    return dict(ordinary=j,competitors=len(rows),excluded=sum(r['upper']<q for r in rows),
                guaranteed=sum(r['lower']>q for r in rows),lower=lo,upper=hi,
                status='closed' if hi<0 else ('open' if lo>0 else 'unresolved'))


def run(job):
    s,pool,pts,k,l=job
    h,r=records(s)
    used=[d['row']['design'] for d in h]
    if pts is None:
        pts=[v['row']['design'] for v in r]
    else:
        pts=[x for x in pts if x not in used]
    e,var=law(h,pts)
    rows=screen(e,var,k,l)
    a=dict(pool=pool,seed=s,k=k,l=l,**summary(rows))
    print(a,flush=True)
    return a,[dict(pool=pool,seed=s,k=k,l=l,**x) for x in rows]


def calculate(root,workers):
    group=[o['row']['design'] for _,_,v in families() for p,s,o in v]
    jobs=[(s,pool,pts,k,l) for k,l in [(32,11),(48,15)] for s in C_SEEDS for pool,pts in [('random',None),('repeat',group)]]
    with ProcessPoolExecutor(workers) as proc:
        data=list(proc.map(run,jobs))
    export(root,'ceiling',[a for a,_ in data])
    export(root,'ceiling_actions',[r for _,seq in data for r in seq])


if __name__=='__main__':
    calculate(Path(sys.argv[1]),int(sys.argv[2]))
