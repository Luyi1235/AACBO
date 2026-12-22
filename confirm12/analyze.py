"""Fixed-menu assessment of the frozen, nominal-voltage aligned V12 optimizer."""
from pathlib import Path
import numpy as np
import pandas as pd
from research_v12.ports import INPUT, predict
from research_v12.identification import Experiment
from .design import ARMS,LABELS,SEEDS,init,prefix,matrix
from .worker import check,digest

def load_panel(root,seed,xs):
    rows=[]
    for i,x in enumerate(xs):
        path=root/'raw'/(prefix(seed,i)+'.json')
        assert digest(path.read_bytes())==path.with_suffix('.sha256').read_text().strip()
        d=check(path,x,'panel')
        r=d['result']; y=d['row']
        ok=y['status']=='complete'
        rows.append(dict(seed=seed,index=i+1,**x,status=y['status'],feasible=int(y['feasible']),
                    J=y['objective'] if ok else np.nan,soc=r['min_soc'] if ok else np.nan,
                    kg=r['kg'] if ok else np.nan,throttle=r['throttle_max'] if ok else np.nan,
                    seconds=d['seconds']))
    return pd.DataFrame(rows)

def replay(seed,designs,labels,nodes=32):
    exp=Experiment(True)
    model=exp.base(designs)
    out=[]; scores=[]
    for mask in range(1,7):
        warm=init(mask)
        initial_classes=set(model[-1][warm])
        assert len(initial_classes)==3 and len(warm)==6
        cache={}
        for method in ARMS:
            seen=warm.copy()
            pending=sorted(set(range(48))-set(warm))
            for t in range(7,11):
                key=tuple(seen)
                # The planner gets only rows already paid for.
                history=labels.iloc[seen].copy()
                if key not in cache:
                    cache[key]=predict(model,history,np.array(pending),nodes=nodes)
                args=dict(seed=seed,mask=mask,method=method,N=t)
                means,pf,score,w=exp.choose(cache[key],method,model,history,pending,args)
                assert np.isfinite(score).all() and (pf>=-1e-12).all() and (pf<=1+1e-12).all()
                choice=int(score.argmax())
                for k,i in enumerate(pending):
                    scores.append(dict(**args,index=i+1,unseen=int(model[-1][i] not in initial_classes),
                            aligned_block=int(i<12),selected=int(k==choice),Jhat=means[1,k],
                            sochat=1-(means[1,k]+means[2,k])/model[3][i],pf=pf[k],score=score[k]))
                j=pending.pop(choice)
                seen.append(j)
                paid=labels.iloc[seen]
                best=paid.loc[paid.feasible==1,'J'].min()
                out.append(dict(**args,index=j+1,feasible=labels.feasible.iat[j],
                    valid=int(labels.status.iat[j]=='complete'),best=best,unseen=int(model[-1][j] not in initial_classes)))
            assert len(set(seen))==10
    return out,scores,exp.lines

def report(steps,scores,bank,dest):
    # No incumbent is imputed for runs with no feasible design.
    overview=steps.groupby(['method','N']).agg(n=('best','size'),successful=('best','count'),
             mean_if_successful=('best','mean'),selected_feasible=('feasible','mean'),
             selected_valid=('valid','mean'),initially_unseen=('unseen','sum')).reset_index()
    overview.to_csv(dest/'performance.csv',index=False)
    pri=scores.query('N==7 and unseen==1').merge(bank[['seed','index','J','soc','status','feasible']],
               on=['seed','index'],validate='many_to_one')
    pri=pri[pri.status=='complete'].copy()
    pri['J_MAE']=abs(pri.Jhat-pri.J)
    pri['SOC_MAE']=abs(pri.sochat-pri.soc)
    pri['Brier']=(pri.pf-pri.feasible)**2
    diag=pri.groupby(['seed','mask','method','aligned_block'])[['J_MAE','SOC_MAE','Brier']].mean()
    diag.groupby(['method','aligned_block']).mean().to_csv(dest/'unseen.csv')
    unit=[];summary=[]
    for n in [7,8,9,10]:
        tab=steps[steps.N==n].pivot(index=['seed','mask'],columns='method',values='best')
        for arm in ARMS[1:]:
            d=tab[arm]-tab.Port
            v=d.groupby('seed').mean()
            for seed,val in v.items():
                unit.append(dict(N=n,ref=arm,seed=seed,matched=int(d.loc[seed].count()),saving=val))
            clean=v.dropna().to_numpy()
            if len(clean):
                rng=np.random.default_rng(86377)
                ci=np.quantile(rng.choice(clean,(20000,len(clean))).mean(1),[.025,.975])
            else:ci=(np.nan,np.nan)
            summary.append(dict(N=n,ref=arm,common=int(d.count()),eligible_seeds=len(clean),
                only_port=int((tab.Port.notna()&tab[arm].isna()).sum()),
                only_ref=int((tab.Port.isna()&tab[arm].notna()).sum()),both_missing=int((tab.Port.isna()&tab[arm].isna()).sum()),
                savings=v.mean(),low=ci[0],high=ci[1],seed_win=int((v>1e-9).sum()),seed_tie=int((v.abs()<=1e-9).sum()),
                seed_loss=int((v< -1e-9).sum())))
    pd.DataFrame(unit).to_csv(dest/'by_seed.csv',index=False)
    pd.DataFrame(summary).to_csv(dest/'paired.csv',index=False)

def settle(root):
    panels=[];steps=[];scores=[];bounds=[]
    for k,xs in matrix().items():
        seed=int(k)
        panel=load_panel(root,seed,xs)
        panels.append(panel)
        a,b,c=replay(seed,panel[INPUT],panel[LABELS])
        steps.extend(a);scores.extend(b);bounds.extend(c)
    bank=pd.concat(panels,ignore_index=True)
    steps=pd.DataFrame(steps);scores=pd.DataFrame(scores)
    assert len(bank)==576 and len(steps)==12*6*len(ARMS)*4
    idx=scores.groupby(['seed','mask','method','N'],sort=False).score.idxmax()
    np.testing.assert_array_equal(scores.loc[idx,'index'].to_numpy(),steps['index'].to_numpy())
    dest=root/'analysis'
    dest.mkdir(exist_ok=True)
    for name,frame in [('bank',bank),('steps',steps),('bounds',pd.DataFrame(bounds)),('scores',scores)]:
        frame.to_csv(dest/(name+'.csv'),index=False)
    report(steps,scores,bank,dest)
