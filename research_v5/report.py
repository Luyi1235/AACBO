"""Seed-paired, conditional and unconditional summaries. 'null' is a real case name."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def read(root,name):
    return pd.read_csv(root/(name+'.csv'),keep_default_na=False,na_values=[''])


def save(out,name,rows):
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.10g',lineterminator='\n')


def summary(s):
    z=np.asarray(s.dropna())
    if not len(z):
        return {}
    boot=np.random.default_rng(5005).choice(z,(10000,len(z)),replace=True).mean(axis=1)
    return dict(seeds=len(z),difference=z.mean(),median=np.median(z),
               low=np.quantile(boot,.025),high=np.quantile(boot,.975),
               better=(z>1.e-8).sum(),tie=(np.abs(z)<=1.e-8).sum(),worse=(z< -1.e-8).sum())


def paired(root,out):
    pairs=[]
    performance=[]
    for s in ('dev','air','bars','archive'):
        d=read(root,s)
        d['gap']=d['last']-d.opt
        d['hit']=d['last'].notna().astype(float)
        for (bars,p),a in d.groupby([d.km.astype(str).eq('bars'),'paired']):
            for c in ['all']+sorted(a.case.unique()):
                b=a if c=='all' else a[a.case==c]
                full=b[b.model=='Full'].set_index(['seed','case','km']).sort_index()
                for model,subset in b.groupby('model'):
                    target=subset.set_index(['seed','case','km']).sort_index()
                    assert target.index.equals(full.index)
                    elig=target.initial.notna()
                    stats=dict(suite=s,bars=int(bars),paired=p,case=c,other=model,n=len(target),initial=int(elig.sum()))
                    def mean(z):
                        return z.groupby('seed').mean().mean()
                    performance.append(dict(**stats,hits=target.hit.sum(),mean_gap=mean(target.gap[elig]),
                         first_same=int((target.x==full.x).sum()),both_same=int(((target.x==full.x)&(target.y==full.y)).sum()),
                         first_pair=target.mate.sum(),feasible=target.active.sum(),calls=2*len(target),fails=target.failed.sum(),
                         after_change=(target.y0!=target.y1).sum(),predicted_option=mean(target.option[elig])))
                    if model!='Full':
                        dgap=(target.gap-full.gap)[elig].groupby('seed').mean()
                        pairs.append(dict(**stats,**summary(dgap)))
    save(out,'comparisons',pairs)
    save(out,'performance',performance)


def control(root,out):
    d=read(root,'controlled')
    rows=[]
    for case,t in d.groupby('mode'):
        by={m:t[t['pick_'+m]==1].set_index('seed') for m in ('full','ordinary','identify','option','greedy')}
        a=by['full']
        for m,v in list(by.items())+[('hidden',by['ordinary'])]:
            y=v['hidden' if m=='hidden' else 'read']
            rows.append(dict(case=case,other=m,changed=int((v.x!=a.x).sum()),mean_full=a['read'].mean(),
                              mean_other=y.mean(),**summary(a['read']-y)))
    save(out,'reference',rows)


def sensitivity(root,out):
    t=read(root,'sensitivity')
    rows=[]
    for bars,d in t.groupby(t.km.eq('bars')):
        base=d[d.grid=='base'].set_index(['seed','case','km']).sort_index()
        fine=d[d.grid=='fine'].set_index(['seed','case','km']).sort_index()
        for name,q in d.groupby('grid'):
            u=q.set_index(['seed','case','km']).sort_index()
            rows.append(dict(bars=int(bars),grid=name,n=len(u),different=(u.Full!=u.Ordinary).sum(),
                        both_hit=(u.Full_J*u.Ordinary_J).notna().sum(),first_diff_base=(u.Full!=base.Full).sum(),
                        first_diff_fine=(u.Full!=fine.Full).sum(),mean=(u.Ordinary_J-u.Full_J).mean(),
                        max_error=u.drift.abs().max()))
    save(out,'numerics',rows)


def flight(root,out):
    rows=[]
    for grid in ('','_32_11','_48_15'):
        t=read(root,'flight'+grid)
        a=t[t.model=='JWS'].set_index('seed')
        for m,g in t.groupby('model'):
            v=g.set_index('seed')
            change=v['last']-a['last']
            rows.append(dict(nodes=grid.strip('_') or '18_7',other=m,n=len(a),
                first_changed=int((a['first']!=v['first']).sum()),last=v['last'].mean(),
                advantage=change.mean(),better=(change>1.e-8).sum(),worse=(change< -1.e-8).sum(),
                signal=v.readS.mean()))
    save(out,'replay',rows)


def main(root,out):
    paired(root,out)
    control(root,out)
    sensitivity(root,out)
    flight(root,out)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
