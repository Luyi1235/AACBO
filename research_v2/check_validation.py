"""Independent trace verification, hit counts and conditional finite-pool regret."""
from pathlib import Path
from statistics import mean
import sys

from .flight import read
from .report import close, export, grouped
from .validation import recipes, protocol, METHODS
from .pools import records


def tables(root,out):
    assert read(root/'validation_meta.json')==protocol()
    payload=read(root/'validation.json')
    results=[]
    last=None
    for (case,km,h,s,m),run in zip(recipes(),payload,strict=True):
        key=(case,km,h,s)
        if key!=last:
            initial,pool=records(*key,size=240)
            last=key
        assert (run['case'],run['km'],run['height'],run['seed'],run['method'])==key+(m,)
        assert run['init']==[r['objective'] if r['feasible'] else None for r in initial]
        valid=[j for j in run['init'] if j is not None]
        init_hit=int(bool(valid))
        opt=min((r['objective'] for r in initial+pool if r['feasible']),default=None)
        if opt is None:
            assert run['optimum'] is None
        else:
            close(run['optimum'],opt)
        taken=set()
        for i,d in enumerate(run['trace'],13):
            idx=d['index']
            assert d['step']==i and 0<=idx<240 and idx not in taken
            taken.add(idx)
            close(d['J'],pool[idx]['objective'])
            assert d['feasible']==pool[idx]['feasible']
            if d['feasible']:
                valid.append(d['J'])
        assert len(taken)==6
        rho=[d['residual_rho'] for d in run['trace'] if 'residual_rho' in d]
        best=min(valid,default=None)
        results.append(dict(case=case,km=km,seed=s,method=m,init_hit=init_hit,
                            hit=int(bool(valid)),best=best,optimum=opt,gap=best-opt if valid else None,
                            rho=mean(rho) if rho else None))
    export(out,'validation_runs',results)
    cells=grouped(results,['case','km','seed'])
    complete=[r for k,g in cells if all(t['hit'] for t in g) for r in g]
    scores=[]
    for keys in (['case','km','method'],['case','method'],['method']):
        for key,g in grouped(results,keys):
            joint=[r for r in complete if all(r[k]==v for k,v in key.items())]
            gaps=[r['gap'] for r in joint]
            hit=[r['gap'] for r in g if r['hit']]
            scores.append(dict(**key,n=len(g),hit=len(hit),init_hit=sum(r['init_hit'] for r in g),
                          n_joint=len(joint),mean_gap_joint=mean(gaps) if gaps else None,
                          mean_gap_hits=mean(hit) if hit else None,
                          mean_rho=mean(r['rho'] for r in g) if key['method']=='P1' else None))
    export(out,'validation_summary',scores)
    pairs=[]
    for m in METHODS:
        if m=='P1':
            continue
        for key,g in cells:
            v={r['method']:r for r in g}
            a,b=v['P1'],v[m]
            diff=a['gap']-b['gap'] if a['hit'] and b['hit'] else None
            pairs.append(dict(**key,other=m,P1_hit=a['hit'],other_hit=b['hit'],P1_minus_other=diff))
    export(out,'validation_pairs',pairs)
    print('Validation checked',len(results),'runs, jointly successful cells',len(complete)//len(METHODS))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions are required')
    tables(Path(sys.argv[1]),Path(sys.argv[2]))
