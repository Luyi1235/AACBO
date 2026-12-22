"""Distinguish prediction from changed histories. Same prefixes, same random targets."""
from pathlib import Path
from statistics import mean
import sys
from research_v2.pools import archive
from research_v2.diagnostics import predictions
from research_v2.profile import build
from research_v2.policy import prepare
from research_v2.flight import read
from research_v2.report import export
from .check_designs import source_dir
from .continue48 import SEEDS


def diagnostic(root,out):
    probes=archive(713000)[1]
    data=[]
    paths=[]
    for s in SEEDS:
        def load(method):
            folder=source_dir(root,s,method)
            return [read(folder/f"{'init' if i<=12 else method}_{i:02d}.json") for i in range(1,49)]
        a,b=load('S1'),load('P1')
        for i,(x,y) in enumerate(zip(a[12:],b[12:],strict=True),13):
            fit=y['detail']['fit']
            paths.append(dict(seed=s,step=i,rho=y['detail']['residual_rho'],
                              endpoint_loss=fit['nll1']-fit['nll'],independent_loss=fit['nll0']-fit['nll'],
                              same_choice=x['row']['design']==y['row']['design'],
                              S1=x['row']['objective'] if x['row']['feasible'] else None,
                              P1=y['row']['objective'] if y['row']['feasible'] else None))
        for n in (12,16,24,28,36,44,48):
            for origin,raw in [('P1',b),('S1',a)]:
                rows=[o['row'] for o in raw[:n]]
                g,h,_=prepare('S1',rows)
                _,d=build(g,h)
                for method in ('S1','P1'):
                    scored=[r for r in predictions(method,rows,probes,s+n) if r['status']=='complete']
                    data.append(dict(seed=s,prefix=n,history=origin,method=method,
                        rho=d['residual_rho'] if method=='P1' else 1.,
                        n=len(scored),rmse=mean(r['error']**2 for r in scored)**.5,
                        crps=mean(r['crps'] for r in scored),brier=mean(r['brier'] for r in scored)))
    export(out,'sharing',data)
    export(out,'profile_path',paths)


if __name__=='__main__':
    diagnostic(Path(sys.argv[1]),Path(sys.argv[2]))
