"""Reconstruct the original pools and check every chosen and counterfactual label."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from zipfile import ZipFile
import json
import math
import sys
from research_v2.bundle import RAW as V2
from research_v2.report import export
from . import bench, follow, third, truss, shadow, analysis
from .data import integrate
from .score import realized
from .bundle import OUT, SUITES, unpack


def matched():
    p=V2/'physics.zip'
    assert sha256(p.read_bytes()).hexdigest()==json.loads((V2/'index.json').read_text())['physics.zip']['sha256']
    with ZipFile(p) as z:
        for k in range(3):
            for n in (125,150,175):
                d,e=[json.loads(z.read(f'physics/pair_{k}_{n}_{b}.json')) for b in ('lfp','nmc')]
                a,b=d['result'],e['result']
                assert abs(a['kg']-b['kg'])<1.e-7
                for field in ('area','ar','taper','eta','twist','speed','climb'):
                    assert d['job'][field]==e['job'][field]
                yield dict(pair=k,lfp=d['job']['parallel'],nmc=n,kg=a['kg'],
                        W_lfp=integrate(d),W_nmc=integrate(e),
                        J_lfp=d['row']['objective'],J_nmc=e['row']['objective'],
                        min_soc_lfp=a['min_soc'],min_soc_nmc=b['min_soc'],
                        different_feasibility=int(d['row']['feasible']!=e['row']['feasible']))


def jobs(suite):
    if suite in ('holdout','dev','archive'):
        for c,k,h,s,_,_,m in bench.jobs(suite):
            yield c,k,h,s,set(m)
    elif suite=='truss':
        for s in truss.SEEDS:
            for c in ('aligned','changed'):
                yield c,'truss',0,s,set(truss.METHODS)
    elif suite in ('next','structure','history'):
        for c,k,h,s in follow.jobs(suite):
            yield c,k,h,s,set(follow.COMMON if k=='truss' else follow.AIR)|set(follow.VARIANTS)
    else:
        for c,k,h,s in third.jobs(suite):
            names=set(third.BASE)
            if k=='truss':
                names&=set(truss.METHODS)
            yield c,k,h,s,names|set(third.OLD)|set(third.NEW)|{"BinarySplit","BinaryJ"}


def same(x,y):
    if y is None:
        assert x==''
    else:
        assert math.isclose(float(x),y,rel_tol=1.e-10,abs_tol=1.e-9),(x,y)


def verify(root):
    total=0
    fixed=analysis.read(root/'shadow.csv')
    ref=analysis.groups(fixed,'suite','case','km','seed','step')
    for suite in SUITES:
        data=analysis.source(root,suite)
        g=analysis.groups(data,'case','km','seed')
        for case,k,h,s,models in jobs(suite):
            init,pool,_=shadow.problem(suite,case,k,h,s)
            opt=bench.best(init+pool)
            rows=analysis.groups(g.pop((case,str(k),str(s))),'model')
            assert set(rows)=={(m,) for m in models}
            for (m,),seq in rows.items():
                assert [int(r['step']) for r in seq]==list(range(13,19))
                left=set(range(len(pool)))
                seen=list(init)
                for r in seq:
                    assert k=='truss' or h==int(r['height'])
                    x,p,t=(int(r[k]) for k in ('index','private_index','transfer_index'))
                    assert {x,p,t}<=left
                    real=pool[x]
                    before=bench.best(seen)
                    same(r['before'],before)
                    same(r['optimum'],opt)
                    assert r['branch']==real['design']['branch']
                    assert int(r['feasible'])==real['feasible']
                    assert int(r['failed'])==(real['status']!='complete')
                    assert 0<=float(r['weight'])<=1
                    def value(i):
                        return (before or 1.)*realized(pool[i],before)
                    for key,i in [('value',x),('local_truth',p),('work_truth',t)]:
                        same(r[key],value(i))
                    if m=='Local':
                        assert x==p
                        if suite in ('next','structure','history'):
                            entry,=ref.pop((suite,case,str(k),str(s),r['step']))
                            assert int(entry['local'])==p and int(entry['shared'])==t
                            same(entry['incumbent'],before)
                            same(entry['local_truth'],value(p))
                            same(entry['work_truth'],value(t))
                            for method in shadow.MODES:
                                j=int(entry[method])
                                assert j in left
                                same(entry[method+'_gain'],value(j))
                    if m=='Work':
                        assert x==t
                    if m in ('Margin','MarginJ'):
                        same(r['floor'],float(r['best_floor']))
                        assert (x!=p)==(float(r['floor'])>0.)
                    if m in ('BinarySplit','BinaryJ'):
                        assert float(r['weight'])==int(float(r['projection'])>.5)
                    if m in ('Decision','Trace','Mean'):
                        v,b=float(r['benefit']),float(r['bias'])
                        assert min(v,b)>=0
                        w=v/(v+b) if v+b else 0.
                        same(r['weight'],w)
                        gain=w*float(r['gap1'])-(1.-w)*float(r['gap0'])
                        same(r['margin'],gain)
                        assert x==(t if gain>0 else p)
                    seen.append(real)
                    left.remove(x)
                    best=bench.best(seen)
                    same(r['best'],best)
                    same(r['gap'],None if best is None else best-opt)
        assert not g
        total+=len(data)
        print(suite,len(data)//6,'trajectories',flush=True)
    assert not ref
    print(total,'decisions,',len(fixed),'matched histories')


def tables(root,out):
    analysis.main(root,out,SUITES)
    export(out,'fixed',list(shadow.summary(analysis.read(root/'shadow.csv'))))
    export(out,'matched',list(matched()))


def main():
    if not __debug__:
        raise RuntimeError('Enable asserts')
    for manifest in OUT.glob('*.sha256'):
        for line in manifest.read_text().splitlines():
            sig,path=line.split()
            assert sha256((OUT.parents[1]/path).read_bytes()).hexdigest()==sig,path
    with TemporaryDirectory() as d:
        root=Path(d)
        unpack(root)
        verify(root)
        tables(root,root)
        for name in ('fixed','matched','runs','summary','decisions','paired'):
            f=name+'.csv'
            assert (root/f).read_bytes()==(OUT/f).read_bytes(),f
    print('All six tables reproduced byte-for-byte.')


if __name__=='__main__':
    main()
