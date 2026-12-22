"""Common-history randomized quadrature check, independent scrambles for reference."""
from pathlib import Path
import json
import sys
import zipfile
import numpy as np
from aacbo import search
from research_v2.policy import prepare
from research_v2.flight import C10
from research_v2.pools import C_SEEDS
from research_v2.report import export
from .conditional import acquisition


def compare(z,seed,n):
    def get(m,i):
        return json.loads(z.read(f'seed_{seed}/{m}_{i:02d}.json'))['row']
    rows=[get('init' if i<=12 else 'AACBO',i) for i in range(1,n+1)]
    probes=[(m,i) for m in ('AACBO','Random') for i in range(n+1,n+7)]
    points=[get(m,i)['design'] for m,i in probes]
    g,h,best=prepare('S1',rows)
    def calculate(draws,k,conditional):
        post=g.fit(h,draws,seed+n*100+k)
        return (acquisition if conditional else search.acquisition)(g,post,points,h,best)[:,0]
    refs=np.stack([calculate(8192,200+i,False) for i in range(4)])
    ref=refs.mean(axis=0)
    result=[]
    stats=[]
    for label,cond in [('S1',False),('C1',True)]:
        val=np.stack([calculate(128,k,cond) for k in range(16)])
        for i,(m,j) in enumerate(probes):
            result.append(dict(seed=seed,prefix=n,method=label,probe=m,step=j,
                               ref=ref[i],ref_se=refs[:,i].std(ddof=1)/2,
                               **{f'estimate_{k+1}':v for k,v in enumerate(val[:,i])}))
        top=val.argmax(axis=1)
        stats.append(dict(seed=seed,prefix=n,method=label,rmse=np.sqrt(((val-ref)**2).mean()),
                          mae=np.abs(val-ref).mean(),zero=(val==0).mean(),
                          gap=(ref.max()-ref[top]).mean(),top=(top==ref.argmax()).mean(),
                          reference_se=np.sqrt(refs.var(axis=0,ddof=1).mean()/4)))
    return result,stats


if __name__=='__main__':
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        results=[]
        summaries=[]
        for seed in C_SEEDS:
            for n in (12,36):
                a,b=compare(z,seed,n)
                results.extend(a)
                summaries.extend(b)
                print(seed,n,flush=True)
    export(Path(sys.argv[1]),'integration',results)
    export(Path(sys.argv[1]),'integration_summary',summaries)
