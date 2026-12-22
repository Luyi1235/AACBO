"""Near-top candidates from the original search, scored repeatedly without new labels."""
import sys
from pathlib import Path
from unittest.mock import patch
import zipfile
import json
import numpy as np
from aacbo import search, Config
from research_v2.policy import prepare
from research_v2.pools import C_SEEDS
from research_v2.flight import C10
from research_v2.report import export
from .conditional import acquisition


def case(z,seed,n):
    def get(i):
        name='init' if i<=12 else 'AACBO'
        return json.loads(z.read(f'seed_{seed}/{name}_{i:02d}.json'))['row']
    rows=[get(i) for i in range(1,n+1)]
    g,h,best=prepare('S1',rows)
    raw=search.acquisition
    candidates=[]
    def collect(g,post,points,h,b):
        with patch.object(search,'acquisition',raw):
            score=raw(g,post,points,h,b)
        candidates.extend(points)
        return score
    with patch.object(search,'acquisition',collect):
        search.select(g,h,best,Config(seed=seed,initial=12,budget=48,draws=128,candidates=512,refine=2))
    pilot=g.fit(h,128,seed+30100+n)
    # Union of the top six from each scoring rule under one independent scramble.
    ids=set()
    for f in (raw,acquisition):
        score=f(g,pilot,candidates,h,best)[:,0]
        ids.update(np.argsort(-score,kind='stable')[:6])
    pts=[candidates[i] for i in sorted(ids)]
    def values(f,draws,k):
        post=g.fit(h,draws,seed+40000+n*100+k)
        return f(g,post,pts,h,best)[:,0]
    a=np.stack([values(raw,8192,200+i) for i in range(4)])
    ref=a.mean(axis=0)
    winner=int(ref.argmax())
    res=[]
    for m,f in [('S1',raw),('C1',acquisition)]:
        scores=np.stack([values(f,128,i) for i in range(16)])
        winners=scores.argmax(axis=1)
        res.append(dict(seed=seed,prefix=n,method=m,points=len(pts),best=ref.max(),
                        top=(winners==winner).mean(),gap=(ref.max()-ref[winners]).mean(),
                        rmse=np.sqrt(np.mean((scores-ref)**2)),reference_se=np.sqrt(a.var(axis=0,ddof=1).mean()/4)))
    return res


if __name__=='__main__':
    rows=[]
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        for s in C_SEEDS:
            for n in (12,36):
                rows.extend(case(z,s,n))
                print(s,n,flush=True)
    export(Path(sys.argv[1]),'contenders',rows)
