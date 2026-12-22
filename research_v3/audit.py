"""Comparable per-trajectory measures, paired by seed. Recompute from raw records."""
from collections import defaultdict
from statistics import mean, median
from itertools import product
from pathlib import Path
import math
import numpy as np
from scipy.stats import binomtest

from research_v2.flight import initial, read, c
from research_v2.altitude import job as high_job
from research_v2.report import check, close, export
from .check_designs import choices, validation_job


def record_check(d,x,name,height):
    fn=c.job if height==750 else high_job
    if d['job']!=fn(x,name) or d['row']['design']!=x:
        raise ValueError(f'Job mismatch {name}')
    check(d)
    r=d['row']
    if r['status']=='failed':
        assert r['objective'] is None and not r['feasible'] and not r['constraints']
    else:
        assert r['status']=='complete' and math.isfinite(r['objective'])


def minimum(rows,cut=.65):
    return min((r['objective'] for r in rows if r['feasible'] and
                .65-r['constraints']['reserve']>=cut),default=None)


def summarize(folder,height,s,m,n,replay=False):
    rows=[]
    active=[]
    trace=[]
    xs=initial(s)
    best=None
    for i in range(1,n+1):
        name=f"{'init' if i<=12 else m}_{i:02d}"
        d=read(folder/(name+'.json'))
        r=d['row']
        x=r['design']
        record_check(d,xs[i-1] if i<=12 else x,name,height)
        assert all(v['design']!=x for v in rows)
        fc=d['detail'].get('forecast')
        if i>12:
            if replay:
                from .compare import decision
                z,info=decision(m,rows,s)
                assert z==x,(s,m,i,'decision')
                if fc:
                    for k,a in fc.items():
                        if isinstance(a,float):
                            close(info['forecast'][k],a,1.e-6)
            if fc:
                assert fc['incumbent']==best
                close(fc['utility']*fc['usability'],d['detail']['score'])
                assert 0<=fc['p_feasible']<=1+1.e-10
                if fc['p_joint'] is not None:
                    assert 0<=fc['p_joint']<=fc['p_feasible']+1.e-10
            else:
                assert d['detail']['phase']=='recovery'
        val=r['objective'] if r['feasible'] else None
        imp=val is not None and best is not None and val<best
        if val is not None and (best is None or imp):
            best=val
        rows.append(r)
        a=dict(seed=s,height=height,method=m,step=i,J=r['objective'],best=best,
               ok=int(r['feasible']),failed=int(r['status']!='complete'),
               gain=int(imp),branch=x['branch'],soc=d['result'].get('min_soc'),
               flags=','.join(d['result']['flags']),violations=','.join(d['result'].get('violations') or []),
               p=fc['p_feasible'] if fc else None,seconds=d['seconds'])
        trace.append(a)
        if i>12:
            active.append(a)
    early=[d['best'] for d in active[:12]]
    errors=[(a['p']-a['ok'])**2 for a in active if not a['failed'] and a['p'] is not None]
    winner=next((i for i,r in enumerate(rows,1) if r['feasible'] and r['objective']==best),None)
    out=dict(seed=s,height=height,method=m,n=n,hit=int(best is not None),
             first=next((v['step'] for v in trace if v['ok']),None),
             early=mean(early) if len(early)==12 and None not in early else None,
             best=best,winner=winner,soc=trace[winner-1]['soc'] if winner else None,
             branch=trace[winner-1]['branch'] if winner else None,
             J655=minimum(rows,.655),J660=minimum(rows,.66),
             active=len(active),feasible=sum(t['ok'] for t in active),failed=sum(t['failed'] for t in active),
             failures_total=sum(t['failed'] for t in trace),improvements=sum(t['gain'] for t in active),
             soc_only=sum(t['violations']=='soc' for t in active),
             brier=mean(errors) if errors else None)
    out.update({f'J{k}':trace[k-1]['best'] for k in (12,16,24,36,48) if k<=n})
    return out,trace


def stats(runs):
    groups=defaultdict(list)
    for r in runs:
        groups[r['method']].append(r)
    for m,rows in groups.items():
        o=dict(method=m,seeds=len(rows))
        for k in ('hit','active','feasible','failed','failures_total','improvements','soc_only'):
            o[k]=sum(r[k] for r in rows)
        o['rate']=o['feasible']/o['active'] if o['active'] else None
        for k in ('best','early','J12','J16','J24','J36','J48','J655','J660','brier'):
            v=[r[k] for r in rows if r.get(k) is not None]
            o[k]=mean(v) if v else None
            o['n_'+k]=len(v)
        yield o


def paired(runs,reference='S1'):
    groups=defaultdict(dict)
    for r in runs:
        assert r['seed'] not in groups[r['method']]
        groups[r['method']][r['seed']]=r
    for other,opp in groups.items():
        if other==reference:
            continue
        assert set(opp)==set(groups[reference])
        diffs=[]
        win=loss=tie=neither=0
        for s,ref in groups[reference].items():
            a,b=ref['best'],opp[s]['best']
            if a is None and b is None:
                neither+=1
            elif a is None:
                loss+=1
            elif b is None:
                win+=1
            else:
                diffs.append(a-b)
                if abs(a-b)<=1.e-8:
                    tie+=1
                elif a<b:
                    win+=1
                else:
                    loss+=1
        out=dict(method=reference,other=other,win=win,loss=loss,tie=tie,neither=neither,
                 jointly_feasible=len(diffs),delta=mean(diffs) if diffs else None,
                 median=median(diffs) if diffs else None)
        if len(opp)>=10:
            # Inference belongs to the single predeclared contrast only.
            if reference=='S1' and other=='Network':
                out['two_sided_sign_p']=binomtest(win,win+loss).pvalue if win+loss else 1.
                if len(diffs)>=2:
                    rng=np.random.default_rng(120012)
                    samples=rng.choice(diffs,(20000,len(diffs)),replace=True).mean(axis=1)
                    out['boot_lo'],out['boot_hi']=np.quantile(samples,[.025,.975])
        yield out


def tables(out,cells,n,replay=False):
    runs=[]
    steps=[]
    for folder,h,s,m in cells:
        r,trace=summarize(folder,h,s,m,n,replay)
        runs.append(r)
        steps.extend(trace)
    export(out,'runs',runs)
    export(out,'steps',steps)
    export(out,'summary',list(stats(runs)))
    export(out,'paired',list(paired(runs)))
    return runs


def verified(directory,cells,out):
    rows=[]
    for folder,h,s,m in cells:
        recs=choices(folder,m)
        r=dict(seed=s,height=h,method=m,charges=len(recs),primary_pass=False,recommendation=None,
               verified_J=None,verified_soc=None)
        for k,(j,i,x,soc) in enumerate(recs):
            name=f'{h}_{s}_{m}_{k}'
            d=read(directory/(name+'.json'))
            a=d['result']
            assert d['job']==validation_job(x,name,h)
            assert d['source']==dict(height=h,seed=s,method=m,level=k,step=i,nominal_J=j,nominal_soc=soc)
            check(d)
            assert a['grid']==[28,14]
            t=d['trim']
            valid=(not a['flags'] and set(t)==set(a['segments']) and all(
                min(v['q_Pa'])>0 and max(map(abs,v['residual']))<=1.e-5
                and max(map(abs,v['elevator_deg']))<=25. and max(map(abs,v['moment_Nm']))<1.
                for v in t.values()))
            assert d['trim_valid']==valid
            passed=bool(valid and a['feasible'])
            label='primary' if k==0 else 'backup'
            r.update({label+'_step':i,label+'_J':j,label+'_soc':soc,label+'_check_J':a['objective_kWh'],
                      label+'_check_soc':a['min_soc'],label+'_pass':passed,label+'_trim':valid})
            if passed and (r['verified_J'] is None or a['objective_kWh']<r['verified_J']):
                r.update(recommendation=label,verified_J=a['objective_kWh'],verified_soc=a['min_soc'])
        rows.append(r)
    export(out,'verified',rows)
    return rows
