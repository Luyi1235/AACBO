"""Isolated 12-core, cold-start confirmation. Reuse V13's verified solver, storage and resume code."""
import os,sys
from pathlib import Path
for k in ('NUMBA','OPENBLAS','OMP','MKL','BLIS','NUMEXPR','VECLIB_MAXIMUM'):os.environ[k+'_NUM_THREADS']='1'
os.environ.update(MPLBACKEND='Agg',VTK_SMP_MAX_THREADS='1',OMP_DYNAMIC='FALSE',PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0,str(Path('base').resolve()))
from v13 import machine as m
from v15.search import propose
from v14.search import propose as v14
from v14.controls import propose_control
import numpy as np
import pandas as pd
from scipy.stats import binomtest
SEEDS=tuple(range(1551000,1563000,1000))
ARMS=('V15','V14','Local','Within','All','State','Pair','FixedNoise','Energy','RawMap')
PRIMARY=('Within','All','State','Pair')
TIE=1e-4
original_protocol=m.protocol
original_suggest=m.suggest

def protocol():
    data=original_protocol()
    assert data['seeds']==list(SEEDS) and data['arms']==list(ARMS)
    data.update(primary='V15',candidates=406,legacy_config_cap=512,refine=2,
        contrasts=list(ARMS[1:]),architecture_contrasts=list(PRIMARY),tie_kWh=TIE,
        shared_first=12,primary_endpoint='N48 best feasible kWh, paired by seed and reported with availability',
        v15_sha256={p:m.signature(Path(p)) for p in ('full15.py','run15.py','v14/__init__.py','v14/decision.py',
            'v14/search.py','v14/controls.py','v15/__init__.py','v15/model.py','v15/search.py')})
    return data

def suggest(seed,arm,n,rows):
    assert n==1+len(rows)
    if arm=='init':return original_suggest(seed,arm,n,rows)
    if arm not in ARMS:raise ValueError(arm)
    if sum(r['status']=='complete' for r in rows)<4:
        return original_suggest(seed,'Linked',n,rows)
    if arm=='V14':return v14(arm,rows,seed)
    if arm=='Local':return propose_control(arm,rows,seed)
    return propose(arm,rows,seed)

def summarize(traces,out):
    out.mkdir(exist_ok=True,parents=True)
    steps=[];weights=[];initial={}
    for (s,a),trace in traces.items():
        if initial.setdefault(s,trace[:12])!=trace[:12]:raise ValueError('Unpaired starts')
        best=None
        leader=None
        for n,d in enumerate(trace,1):
            r=d['row'];info=d['detail']['info']
            old=best
            x=r['design']
            k=m.model.groups(x)[3]
            prev=m.model.groups(leader)[3] if leader is not None else None
            step=('no_incumbent' if leader is None else 'other_architecture' if k!=prev else
                  'other_count' if x['parallel']!=leader['parallel'] else 'same_configuration')
            first=old is None and r['feasible']
            if first or (r['feasible'] and r['objective']<old):
                best=r['objective']
                leader=x
            if n>12 and info.get('phase')!='recovery':assert info['candidates']==406
            steps.append(dict(seed=s,method=a,N=n,J_kWh=r['objective'],best=best,feasible=r['feasible'],
                failed=r['status']!='complete',seconds=d['seconds'],selection_s=d['detail']['selection_s'],
                source=info.get('source'),pred_J=info.get('pred_J'),pred_soc=info.get('pred_soc'),
                incumbent_before=old,improved=bool(r['feasible'] and old is not None and best<old-TIE),
                selected_arch=k,previous_arch=prev,move=step,first_feasible=first,
                saving_kWh=0. if old is None else old-best,
                positive_MC=info.get('positive_MC'),**r['design'],**r['constraints']))
            for node,w in info.get('weights',{}).items():
                if len(w)!=4 or not np.isclose(sum(w),1):raise ValueError('Invalid mixture')
                weights.append(dict(seed=s,method=a,N=n,node=node,p_smooth=info.get('smooth_probability',{}).get(node,0.),**dict(zip(['all','wing','cell','pair'],w))))
    b=pd.DataFrame(steps)
    b['best']=b['best'].astype(float)
    b.to_csv(out/'steps.csv',index=False)
    pd.DataFrame(weights).to_csv(out/'weights.csv',index=False)
    b.groupby(['method','N']).agg(n=('seed','size'),available=('best','count'),mean_best_kWh=('best','mean'),
        median_best_kWh=('best','median'),feasible_rate=('feasible','mean'),
        selection_s=('selection_s','mean')).to_csv(out/'curves.csv')
    # Every active evaluation belongs to exactly one class, even failed jobs.
    active=b[b.N>12]
    moves=active.groupby(['method','seed','move']).agg(
        evaluations=('N','size'),feasible=('feasible','sum'),failures=('failed','sum'),
        first_feasible=('first_feasible','sum'),improvements=('improved','sum'),saving_kWh=('saving_kWh','sum'))
    assert moves.evaluations.sum()==len(active)
    moves.to_csv(out/'moves.csv')
    pairs=[];by_seed=[];stats=[]
    for t in range(12,int(b.N.max())+1,12):
        f=b[b.N==t].pivot(index='seed',columns='method',values='best')
        for a in f.columns:
            v=b[(b.method==a)&(b.N>12)&(b.N<=t)]
            stats.append(dict(method=a,N=t,seeds=len(f),available=f[a].count(),mean_best_kWh=f[a].mean(),
                median_best_kWh=f[a].median(),active_feasibility=v.feasible.mean(),failures=v.failed.sum()))
            if a=='V15':continue
            d=(f[a]-f.V15).dropna()
            for s,g in d.items():by_seed.append(dict(seed=s,N=t,reference=a,saving_kWh=g))
            lo=hi=np.nan
            if len(d)>1:
                boot=np.random.default_rng(86377).choice(d.to_numpy(),(20000,len(d))).mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
            w=int(sum(d>TIE));l=int(sum(d< -TIE))
            loo=(d.sum()-d)/(len(d)-1) if len(d)>1 else pd.Series(dtype=float)
            pairs.append(dict(reference=a,N=t,matched=len(d),only_V15=(f.V15.notna()&f[a].isna()).sum(),
                only_ref=(f.V15.isna()&f[a].notna()).sum(),neither=(f.V15.isna()&f[a].isna()).sum(),
                mean_saving_kWh=d.mean(),median_saving_kWh=d.median(),min_loo=loo.min(),max_loo=loo.max(),lo95=lo,hi95=hi,wins=w,draws=len(d)-w-l,losses=l,
                sign_p=binomtest(w,w+l).pvalue if w+l else 1.))
    # One pre-specified family at N48. Intermediate checks are descriptive only.
    family=sorted((q for q in pairs if q['N']==48 and q['reference'] in PRIMARY),key=lambda q:q['sign_p'])
    adjusted=0.
    for j,q in enumerate(family):
        adjusted=max(adjusted,min(1.,(len(family)-j)*q['sign_p']))
        q['holm_p']=adjusted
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
    for opt,default in (('--solver','solver'),('--out','fresh15')):
        if not any(arg==opt or arg.startswith(opt+'=') for arg in sys.argv[1:]):sys.argv.extend([opt,default])
    m.main()
