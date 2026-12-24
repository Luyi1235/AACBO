"""Isolated 12-core, cold-start confirmation. Reuse V13's verified solver, storage and resume code."""
import os,sys
from pathlib import Path
for k in ('NUMBA','OPENBLAS','OMP','MKL','BLIS','NUMEXPR','VECLIB_MAXIMUM'):os.environ[k+'_NUM_THREADS']='1'
os.environ.update(MPLBACKEND='Agg',VTK_SMP_MAX_THREADS='1',OMP_DYNAMIC='FALSE',PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0,str(Path('base').resolve()))
from v13 import machine as m
from v14.search import propose
from v14.controls import propose_control
import numpy as np
import pandas as pd
from scipy.stats import binomtest
SEEDS=tuple(range(1451000,1463000,1000))
ARMS=('V14','V13B','Local','Within','All','State','Neighbor','PoolOnly','IntegralOnly')
original_protocol=m.protocol
original_suggest=m.suggest

def protocol():
    data=original_protocol()
    assert data['seeds']==list(SEEDS) and data['arms']==list(ARMS)
    data.update(primary='V14',candidates=406,legacy_config_cap=512,refine=2,
        contrasts=['Local','Within','All','State','V13B','Neighbor','PoolOnly','IntegralOnly'],
        shared_first=12,primary_endpoint='N48 best feasible kWh, paired by seed and reported with availability',
        v14_sha256={p:m.signature(Path(p)) for p in ('full14.py','v14/__init__.py','v14/decision.py',
                                                   'v14/search.py','v14/controls.py')})
    return data

def suggest(seed,arm,n,rows):
    assert n==1+len(rows)
    if arm=='init':return original_suggest(seed,arm,n,rows)
    if arm not in ARMS:raise ValueError(arm)
    if arm=='V13B' or sum(r['status']=='complete' for r in rows)<4:
        return original_suggest(seed,'Linked',n,rows)
    if arm in ('Local','Within'):return propose_control(arm,rows,seed)
    return propose(arm,rows,seed)

def summarize(traces,out):
    out.mkdir(exist_ok=True,parents=True)
    steps=[];weights=[];initial={}
    for (s,a),trace in traces.items():
        if initial.setdefault(s,trace[:12])!=trace[:12]:raise ValueError('Unpaired starts')
        best=None
        for n,d in enumerate(trace,1):
            r=d['row'];info=d['detail']['info']
            if r['feasible']:best=r['objective'] if best is None else min(r['objective'],best)
            if n>12 and info.get('phase')!='recovery':assert info['candidates']==406
            steps.append(dict(seed=s,method=a,N=n,J_kWh=r['objective'],best=best,feasible=r['feasible'],
                failed=r['status']!='complete',seconds=d['seconds'],selection_s=d['detail']['selection_s'],
                source=info.get('source'),positive_MC=info.get('positive_MC'),**r['design'],**r['constraints']))
            for node,w in info.get('weights',{}).items():
                if len(w)!=4 or not np.isclose(sum(w),1):raise ValueError('Invalid mixture')
                weights.append(dict(seed=s,method=a,N=n,node=node,**dict(zip(['all','wing','cell','pair'],w))))
    b=pd.DataFrame(steps)
    b['best']=b['best'].astype(float)
    b.to_csv(out/'steps.csv',index=False)
    pd.DataFrame(weights).to_csv(out/'weights.csv',index=False)
    b.groupby(['method','N']).agg(n=('seed','size'),available=('best','count'),mean_best_kWh=('best','mean'),
        median_best_kWh=('best','median'),feasible_rate=('feasible','mean'),
        selection_s=('selection_s','mean')).to_csv(out/'curves.csv')
    pairs=[];by_seed=[];stats=[]
    for t in range(12,int(b.N.max())+1,12):
        f=b[b.N==t].pivot(index='seed',columns='method',values='best')
        for a in f.columns:
            v=b[(b.method==a)&(b.N>12)&(b.N<=t)]
            stats.append(dict(method=a,N=t,seeds=len(f),available=f[a].count(),mean_best_kWh=f[a].mean(),
                median_best_kWh=f[a].median(),active_feasibility=v.feasible.mean(),failures=v.failed.sum()))
            if a=='V14':continue
            d=(f[a]-f.V14).dropna()
            for s,g in d.items():by_seed.append(dict(seed=s,N=t,reference=a,saving_kWh=g))
            lo=hi=np.nan
            if len(d)>1:
                boot=np.random.default_rng(86377).choice(d.to_numpy(),(20000,len(d))).mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
            w=int(sum(d>1e-9));l=int(sum(d< -1e-9))
            pairs.append(dict(reference=a,N=t,matched=len(d),only_V14=(f.V14.notna()&f[a].isna()).sum(),
                only_ref=(f.V14.isna()&f[a].notna()).sum(),neither=(f.V14.isna()&f[a].isna()).sum(),
                mean_saving_kWh=d.mean(),lo95=lo,hi95=hi,wins=w,draws=len(d)-w-l,losses=l,
                sign_p=binomtest(w,w+l).pvalue if w+l else 1.))
    for data,name in ((pairs,'paired'),(by_seed,'by_seed'),(stats,'summary')):
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)

# Configure the same worker entry point in the parent and spawned interpreters.
# No files or solver functions in the original repositories are modified.
def configure():
    m.SEEDS=SEEDS;m.ARMS=ARMS
    m.protocol=protocol;m.suggest=suggest;m.summarize=summarize

if __name__ in ('__main__','__mp_main__'):
    configure()
if __name__=='__main__':
    for opt,default in (('--solver','solver'),('--out','fresh14')):
        if not any(arg==opt or arg.startswith(opt+'=') for arg in sys.argv[1:]):sys.argv.extend([opt,default])
    m.main()
