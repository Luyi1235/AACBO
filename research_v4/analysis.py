"""Paired summaries, keeping the seed as the unit of independent replication."""
from collections import defaultdict
from statistics import mean, median
from pathlib import Path
import csv,sys
import numpy as np
from research_v2.report import export


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def groups(data,*keys):
    g=defaultdict(list)
    for r in data:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def avg(seq):
    x=[t for t in seq if t is not None]
    return mean(x) if x else None


def runs(data):
    result=[]
    for (suite,s,c,k,m),rows in groups(data,'suite','seed','case','km','model').items():
        assert [int(r['step']) for r in rows]==list(range(13,19))
        assert len({r['index'] for r in rows})==6
        a,b=rows[0],rows[-1]
        assert all(float(r['gap'])>=-1.e-8 for r in rows if r['gap'])
        assert all(float(r['best'])<=float(r['before']) for r in rows if r['before'])
        init=bool(a['before'])
        first=next((int(r['step']) for r in rows if r['before'] and float(r['value'])>1.e-8),None)
        result.append(dict(suite=suite,seed=s,case=c,km=k,model=m,init=int(init),
          early=mean(float(r['gap']) for r in rows) if init else None,
          hit=int(bool(b['best'])),last=float(b['gap']) if b['gap'] else None,
          feasible=sum(int(r['feasible']) for r in rows),failed=sum(int(r['failed']) for r in rows),
          first_improve=first,mean_weight=mean(float(r['weight']) for r in rows)))
    return result


def summary(run):
    for (suite,c,m),seq in groups(run,'suite','case','model').items():
        rec=dict(suite=suite,case=c,model=m,groups=len(seq),
            init=sum(a['init'] for a in seq),hits=sum(a['hit'] for a in seq),
            active=6*len(seq),feasible=sum(a['feasible'] for a in seq),failed=sum(a['failed'] for a in seq))
        for field in ('early','last','mean_weight'):
            v=[avg(a[field] for a in g) for g in groups(seq,'seed').values()]
            rec[field]=avg(v)
            rec['n_'+field]=sum(z is not None for z in v)
        yield rec


def paired(run):
    for (suite,),data in groups(run,'suite').items():
        cases=sorted({r['case'] for r in data})
        sets={c:[c] for c in cases}
        if suite in ('holdout','dev','next','third'):
            sets.update(conversion=['local','reverse'],aero=['broken','shift'],all=cases)
        for label,allowed in sets.items():
            chosen=[r for r in data if r['case'] in allowed]
            by={key[0]:v for key,v in groups(chosen,'model').items()}
            for ref in ('Work','Gain','Press','Margin','Decision','Corrected','Split','Binary'):
                if ref=='Binary' and 'BinarySplit' not in by:
                    continue
                if ref not in by:
                    continue
                for m in by:
                    if m==ref:
                        continue
                    def pairs(method):
                        return {(r['seed'],r['case'],r['km']):r for r in by[method]}
                    a,b=pairs(ref),pairs(m)
                    assert set(a)==set(b)
                    for field in ('early','last'):
                        d=defaultdict(list)
                        for key in a:
                            left,right=a[key][field],b[key][field]
                            if left is not None and right is not None:
                                d[key[0]].append(left-right)
                        if not d:
                            continue
                        z=np.asarray([mean(d[s]) for s in sorted(d)])
                        ci=np.random.default_rng(4901).choice(z,(10000,len(z)),replace=True).mean(axis=1)
                        yield dict(suite=suite,case=label,ref=ref,other=m,metric=field,
                             pairs=sum(map(len,d.values())),seeds=len(z),delta=z.mean(),median=median(z),
                             low=np.quantile(ci,.025),high=np.quantile(ci,.975),
                             win=int((z < -1.e-8).sum()),tie=int((np.abs(z)<=1.e-8).sum()),
                             loss=int((z > 1.e-8).sum()))


def decision(data):
    for (suite,c,m),rows in groups(data,'suite','case','model').items():
        if m not in ('Gain','Energy','EI','FullGate','Press','Margin','Binary','PressJ','MarginJ','Trace','Decision','Mean','Corrected','Split','BinaryJ','BinarySplit'):
            continue
        seq=[r for r in rows if r['before']]
        a=np.array([float(r['local_truth']) for r in seq])
        b=np.array([float(r['work_truth']) for r in seq])
        z=np.array([float(r['value']) for r in seq])
        pos,neg=b>a+1.e-8,a>b+1.e-8
        loss=[r for r in rows if r.get('loss')]
        yield dict(suite=suite,case=c,model=m,steps=len(seq),
          switches=sum(r['private_index']!=r['index'] for r in seq),
          helped=int((z>a+1.e-8).sum()),harmed=int((z<a-1.e-8).sum()),
          different=sum(r['private_index']!=r['transfer_index'] for r in seq),
          helpful=int(pos.sum()),harmful=int(neg.sum()),neutral=int((~(pos|neg)).sum()),
          harm_mitigated=int(((z>b+1.e-8)&neg).sum()),harm_avoided=int(((z>=a-1.e-8)&neg).sum()),
          help_kept=int(((z>=b-1.e-8)&pos).sum()),worse_than_both=int((z<np.minimum(a,b)-1.e-8).sum()),
          local_gain=a.sum(),work_gain=b.sum(),actual_gain=z.sum(),
          private_crps=avg(float(r['base']) for r in loss),transfer_crps=avg(float(r['full']) for r in loss),
          mixed_crps=avg(float(r['loss']) for r in loss))


def source(root,suite):
    raw=read(root/(suite+'.csv'))
    if suite in ('third','bars','reuse') and (root/'minimal.csv').exists():
        # Post-hoc controls share these exact trajectories' seeds, not their outputs.
        def label(r):
            if r['km']=='truss':
                return 'bars'
            return 'reuse' if r['case']=='archive' else 'third'
        raw.extend(r for r in read(root/'minimal.csv') if label(r)==suite)
    return raw


def main(root,out,suites):
    raw=[dict(r,suite=suite) for suite in suites for r in source(root,suite)]
    r=runs(raw)
    export(out,'runs',r)
    export(out,'summary',list(summary(r)))
    export(out,'paired',list(paired(r)))
    export(out,'decisions',list(decision(raw)))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
