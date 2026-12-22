"""Reconstruct pools, pairings and observed outcome records independently of the planner."""
from tempfile import TemporaryDirectory
from hashlib import sha256
import sys
import csv
from pathlib import Path
from .bundle import RESULTS,unpack
from . import study,problems,report,field,disjoint
from .transport import archived
from .controlled import make
from research_v2.report import export
from research_v4.bench import best
import numpy as np


def equal(a,b):
    if b is None:
        assert a==''
    else:
        assert np.isclose(float(a),b,rtol=1.e-10,atol=1.e-9),(a,b)


def read(root,s):
    with (root/(s+'.csv')).open() as f:
        return list(csv.DictReader(f))


def key(t):
    return t['case'],t['km'],int(t['seed']),int(t['paired'])


def pool_check(root,s):
    from collections import defaultdict
    grouped=defaultdict(dict)
    for row in read(root,s):
        a=grouped[key(row)]
        assert row['model'] not in a
        a[row['model']]=row
    candidates=defaultdict(dict)
    for r in read(root,s+'_actions'):
        assert float(r['option'])>=-1.e-12
        equal(r['full'],float(r['option'])+float(r['ordinary']))
        candidates[key(r)][int(r['x'])]=r
    count=0
    for job in study.jobs(s):
        c,k,h,seed,paired=job
        i=c,str(k),seed,int(paired)
        a=grouped.pop(i)
        cand=candidates.pop(i)
        hist,pool,m=problems.problem(job)
        opt=best(hist+pool)
        indices=problems.paired_indices(hist,[r['design'] for r in pool])
        models=set('Full Ordinary Hidden Regime EI Identify Moment Pooled Private V4'.split())
        if indices:
            models.update(('Pair','PairVar'))
        assert len(cand)==12 and set(a)==models
        for name,col in [('Full','full'),('Ordinary','ordinary'),('Hidden','ordinary'),
                         ('Regime','regime_only'),('Identify','classification')]:
            assert int(a[name]['x'])==max(cand,key=lambda j:(float(cand[j][col]),-j))
        for name,r in a.items():
            x,y=map(int,(r['x'],r['y']))
            assert 0<=x<len(pool) and 0<=y<len(pool) and x!=y
            assert int(r['mate'])==int(x in indices)
            if name.startswith('Pair'):
                assert x in indices
            equal(r['initial'],best(hist))
            equal(r['opt'],opt)
            equal(r['first_best'],best(hist+[pool[x]]))
            for suffix in ('','0','1'):
                j=int(r['y'+suffix])
                assert 0<=j<len(pool) and x!=j
                equal(r['last'+suffix],best(hist+[pool[x],pool[j]]))
            assert int(r['active'])==sum(int(pool[j]['feasible']) for j in (x,y))
            assert int(r['failed'])==sum(pool[j]['status']!='complete' for j in (x,y))
            if name in ('Ordinary','Full','Hidden','EI','Identify','Pair','PairVar','Regime'):
                assert r['y']==r['y0' if name=='Hidden' else 'y1']
            count+=1
    assert not grouped and not candidates
    return count


def flight_check(root):
    families=field.families()
    m={p+'/'+s:d['row'] for _,_,v in families for p,s,d in v}
    assert len(m)==74
    out=[]
    for seed in disjoint.C_SEEDS:
        h,p=disjoint.records(seed)
        h=[t['row'] for t in h]
        p=[t['row'] for t in p]
        for tag in ('','_32_11','_48_15'):
            seq=[r for r in read(root,'flight'+tag) if int(r['seed'])==seed]
            assert len(seq)==6
            for r in seq:
                x,y=m[r['first']],m[r['second']]
                assert x!=y and x not in h and y not in h
                equal(r['last'],best(h+[x,y]))
        for r in read(root,'disjoint'):
            if int(r['seed'])!=seed:
                continue
            x,y=int(r['x']),int(r['y'])
            assert x!=y and 0<=x<36 and 0<=y<36
            equal(r['last'],best(h+[p[x],p[y]]))
            if r['model']=='JWS' and r['k']=='48':
                out.append(dict(seed=seed,initial=best(h),best=float(r['last']),optimum=best(h+p),
                              gap=float(r['last'])-best(h+p)))
    assert len(out)==10
    export(root,'headroom',out)


def check_bounds(root):
    from .bounds import enclose
    from .flight_operator import law
    pool=[o for _,_,seq in field.families() for _,_,o in seq]
    rows=[]
    for s in (716000,720000):
        hist,_=disjoint.records(s)
        pts=[r['row']['design'] for r in pool if r['row']['design'] not in [a['row']['design'] for a in hist]]
        e,_=law(hist,pts)
        rows+=[dict(seed=s,**v) for v in enclose(e)]
    export(root,'bounds',rows)


def verify():
    if not __debug__:
        raise ValueError('Enable assertions')
    for path in RESULTS.glob('*.sha256'):
        for line in path.read_text().splitlines():
            signature,name=line.split()
            assert sha256((RESULTS.parents[1]/name).read_bytes()).hexdigest()==signature,name
    with TemporaryDirectory() as temp:
        root=Path(temp)
        unpack(root)
        for s in ('dev','air','bars','archive'):
            print(s,pool_check(root,s),flush=True)
        cr=report.read(root,'controlled')
        assert set(cr['mode'])=={'weak','nominal','null'} and len(cr)==9216
        assert np.all(cr['option']>=-1.e-10) and np.all(cr['option']<=cr['bound']+1.e-8)
        assert np.all(cr.loc[cr['mode']=='null','rank']==0)
        for name in ('full','ordinary','option'):
            g=cr.groupby(['seed','mode'])
            selected=cr[cr['pick_'+name]==1]
            assert len(selected)==768
            assert np.allclose(g[name].max(),selected.set_index(['seed','mode'])[name].sort_index())
        report.main(root,root)
        flight_check(root)
        export(root,'transport',list(archived()))
        r=field.measure()
        export(root,'audit',r)
        export(root,'field',list(field.summarise(r)))
        check_bounds(root)
        from .ceiling import calculate
        calculate(root,4)
        for p in sorted(RESULTS.glob('*.csv')):
            assert p.read_bytes()==(root/p.name).read_bytes(),p.name
        print('OK: schedules, options, raw labels, field transfer and summary tables')


if __name__=='__main__':
    verify()
