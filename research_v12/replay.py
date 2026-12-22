"""Chronological replay. All groups and algorithms use the same deterministic menus."""
from itertools import product
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from .ports import priors,predict,forecast,log_bf,INPUT,ARMS,PORTS,PARTS

HERE=Path(__file__).parent

def masks(pair):
    start=np.arange(12)
    for k in range(1,7):
        bits=np.array([int(i) for i in f'{k:03b}'])
        h=start[pair[:12]%2==bits[pair[:12]//2]]
        assert len(h)==6 and len(set(pair[h]))==3
        yield 'sparse',k,list(h)
    yield 'full',7,list(start)

def settled(bank,seen):
    feasible=bank.iloc[seen].query('feasible==1').J
    return feasible.min() if len(feasible) else np.nan

def run(bank,seed,nodes=32,extension=None):
    initial=[]
    steps=[]
    choices=[]
    probs=[]
    base=priors(bank[INPUT]) if extension is None else extension.base(bank[INPUT])
    _,_,pack,C,V,pair=base
    assert len(bank)==48 and (bank.step.to_numpy()==np.arange(1,49)).all()
    assert bank[INPUT].duplicated().sum()==0
    labels=bank[['status','kg','J','soc','throttle','feasible']]
    for coverage,mask,start in masks(pair):
        new=~np.isin(pair,pair[start])
        cache={}
        for strategy in (ARMS if extension is None else extension.arms):
            seen=start.copy()
            before=settled(bank,seen)
            pending=list(range(12,48))
            for t in range(1,5):
                args=dict(coverage=coverage,seed=seed,mask=mask,method=strategy,t=t)
                history=tuple(seen)
                if history not in cache:
                    cache[history]=predict(base,labels.iloc[seen],np.array(pending),nodes=nodes)
                state=cache[history]
                means,pf,g,w=forecast(state,strategy) if extension is None else extension.choose(state,strategy,base,labels.iloc[seen],pending,args)
                assert np.isfinite(g).all() and pf.min()>=0 and pf.max()<=1.00000001
                i=int(g.argmax())
                m=pending[i]
                j,so=means[1],1-(means[1]+means[2])/C[pending]
                for k,idx in enumerate(pending):
                    choices.append(dict(**args,index=idx+1,pair=pair[idx],unseen=int(new[idx]),selected=int(idx==m),
                         kWh=j[k],kg=means[0,k]+pack[idx],soc=so[k],throttle=means[3,k]/V[idx],pf=pf[k],score=g[k]))
                if t==1:
                    for port,z in zip(PORTS,w):
                        probs.append(dict(**args,port=port,**dict(zip(PARTS,z)),logBF=log_bf(state[0])))
                # Reveal just one outcome after the complete score vector is logged.
                seen.append(pending.pop(i))
                r=labels.iloc[m]
                steps.append(dict(**args,index=m+1,pair=pair[m],unseen=int(new[m]),best0=before,
                                  best=settled(bank,seen),available=r.status=='complete',feasible=r.feasible,J=r.J))
    return steps,choices,probs

def summarize(steps,scores,bank,path):
    # Only post-hoc diagnostics may access all labels.
    baseline=steps[steps.method=='Tied'][['coverage','seed','mask','t','best','index']].rename(columns={'best':'ref','index':'ref_i'})
    pair=steps.merge(baseline,on=['coverage','seed','mask','t'],validate='many_to_one')
    pair['win']=(pair.best<pair.ref-1e-9).astype(int)
    pair['loss']=(pair.best>pair.ref+1e-9).astype(int)
    pair['tie']=(abs(pair.best-pair.ref)<=1e-9).astype(int)
    pair['saving']=pair.ref-pair.best
    pair['changed']=pair['index']!=pair.ref_i
    cols=['coverage','method','t']
    sums=pair.groupby(cols).agg(N=('best','size'),success=('best','count'),mean=('best','mean'),
              saved=('saving','mean'),changed=('changed','sum'),wins=('win','sum'),ties=('tie','sum'),
              losses=('loss','sum'),new=('unseen','sum'),feasible=('feasible','sum')).reset_index()
    seed=pair.groupby(cols+['seed']).agg(saving=('saving','mean'),matched=('saving','count')).reset_index()
    seed.to_csv(path/'paired.csv',index=False)
    rng=np.random.default_rng(110223)
    take=rng.integers(0,10,(20000,10))
    for i,r in sums.iterrows():
        a=seed[(seed.coverage==r.coverage)&(seed.t==r.t)&(seed.method==r.method)].saving.to_numpy()
        sums.loc[i,'gain_seed_avg']=np.nanmean(a)
        sums.loc[i,['lo','hi']]=np.nanquantile(np.nanmean(a[take],axis=1),[.025,.975])
    sums.to_csv(path/'summary.csv',index=False)
    print(sums[sums.t==4].round(6).to_string(index=False))
    valid=scores.loc[(scores.t==1)&(scores.unseen==1)].merge(bank.rename(columns={'step':'index'}),on=['seed','index'],suffixes=('','_true'),validate='many_to_one')
    assert valid.shape[0]==3*360*steps.method.nunique()
    valid=valid[valid.status=='complete'].copy()
    for k in ['soc','kg','throttle']:
        valid[k+'_error']=abs(valid[k]-valid[k+'_true'])
    valid['J_error']=abs(valid.kWh-valid.J)
    valid['Brier']=(valid.pf-valid.feasible)**2
    means=valid.groupby(['seed','mask','method'])[['J_error','soc_error','kg_error','throttle_error','Brier']].mean()
    assert len(means)==60*steps.method.nunique()
    means=means.groupby('method').mean()
    means.to_csv(path/'errors.csv')
    print(means.round(7))

def main(dest,nodes,extension=None):
    dest.mkdir(exist_ok=True,parents=True)
    bank=pd.read_csv(HERE/'random.csv',float_precision='round_trip')
    s=[];c=[];p=[]
    for seed,group in bank.groupby('seed'):
        a,b,d=run(group.reset_index(drop=True),seed,nodes=nodes,extension=extension)
        s.extend(a);c.extend(b);p.extend(d)
    steps=pd.DataFrame(s);scores=pd.DataFrame(c)
    steps.to_csv(dest/'steps.csv',index=False)
    scores.to_csv(dest/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(p).to_csv(dest/'partitions.csv',index=False)
    summarize(steps,scores,bank,dest)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 32)
