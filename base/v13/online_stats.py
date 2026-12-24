"""Derive online performance only from evaluated designs, without a menu oracle."""
import numpy as np
import pandas as pd

def summarize(traces,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[];weights=[];init={}
    for (s,a),trace in traces.items():
        best=None
        if init.setdefault(s,trace[:12])!=trace[:12]:raise ValueError('Unpaired initialization')
        for n,d in enumerate(trace,1):
            r=d['row']
            if r['feasible']:
                best=min(best,r['objective']) if best is not None else r['objective']
            info=d['detail']['info']
            rows.append(dict(seed=s,method=a,N=n,J_kWh=r['objective'],valid=r['status']=='complete',
                       feasible=r['feasible'],best=best,seconds=d['seconds'],selection_s=d['detail']['selection_s'],
                       **r['design'],**r['constraints']))
            for node,v in info.get('weights',{}).items():
                if len(v)!=4:continue
                if not np.isclose(sum(v),1):raise ValueError('Weights')
                weights.append(dict(seed=s,method=a,N=n,response=node,**dict(zip(['all','wing','cell','pair'],v))))
    d=pd.DataFrame(rows)
    for col in ('best','J_kWh'):d[col]=d[col].astype(float)
    d.to_csv(out/'steps.csv',index=False)
    pd.DataFrame(weights).to_csv(out/'weights.csv',index=False)
    d.groupby(['method','N']).agg(n=('seed','size'),available=('best','count'),mean_best_kWh=('best','mean'),
        median_best_kWh=('best','median'),active_point_feasible=('feasible','mean'),
        MDA_s=('seconds','mean'),selection_s=('selection_s','mean')).to_csv(out/'curves.csv')
    pairs=[];deltas=[];stats=[]
    for n in range(12,int(d.N.max())+1,12):
        tab=d[d.N==n].pivot(index='seed',columns='method',values='best')
        for ref in tab.columns:
            active=d[(d.N>12)&(d.N<=n)&(d.method==ref)]
            stats.append(dict(method=ref,N=n,seeds=len(tab),available=tab[ref].count(),
                       J_if_feasible=tab[ref].mean(),active_feasibility=active.feasible.mean(),
                       failures=(~active.valid).sum(),selection_s=active.selection_s.mean()))
            if ref=='Linked':continue
            diff=(tab[ref]-tab.Linked).dropna()
            for s,v in diff.items():deltas.append(dict(seed=s,ref=ref,N=n,saving_kWh=v))
            lo=hi=np.nan
            if len(diff)>=2:
                boot=np.random.default_rng(86377).choice(diff.to_numpy(),(20000,len(diff))).mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
            pairs.append(dict(N=n,method='Linked',ref=ref,matched=len(diff),seeds=len(tab),
                only_linked=int((tab.Linked.notna() & tab[ref].isna()).sum()),
                only_ref=int((tab.Linked.isna() & tab[ref].notna()).sum()),
                neither=int((tab.Linked.isna() & tab[ref].isna()).sum()),saving_kWh=diff.mean(),
                low=lo,high=hi,win=(diff>1e-9).sum(),tie=(diff.abs()<=1e-9).sum(),loss=(diff< -1e-9).sum()))
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
    pd.DataFrame(deltas).to_csv(out/'by_seed.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'summary.csv',index=False)
