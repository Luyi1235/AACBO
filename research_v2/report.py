"""Verify charged evaluations and regenerate tables. No RCAIDE import required."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import mean
import zipfile

from .flight import read, c, C10, digest, initial
from .physics import cases
from .shortlist import recommendations
from . import altitude
from .pools import tasks, records
from .profile import decide
from .extension import meta as extension_meta
from .run import manifest

HERE = Path(__file__).resolve().parent


def close(x,y,eps=1.e-7):
    if not math.isclose(x,y,abs_tol=eps,rel_tol=0.):
        raise ValueError((x,y))


def export(root, name, rows):
    root.mkdir(exist_ok=True, parents=True)
    with (root/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        out = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                             lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def check(d):
    r = d['result']
    if r['flags']==['arithmetic']:
        assert not d['row']['feasible'] and d['row']['objective'] is None and d['row']['status']=='failed'
        return
    if 'row' in d:
        assert c.record(d['row']['design'],r)==d['row']
    legs = list(r['segments'].values())
    assert len(legs)==4 and r['fidelity']=='Complex'
    def integral(k):
        return sum(w*v for t in legs for w,v in zip(t['weights_s'],t[k],strict=True))/3.6e6
    j = integral('power_W')
    close(j,r['terminal_kWh'])
    close(integral('heat_abs_W'),r['heat_kWh'])
    close(min(z for t in legs for z in t['soc']),r['min_soc'])
    u = [v for t in legs for k in ('left','right') for v in t[k]]
    close(min(u),r['throttle_min'])
    close(max(u),r['throttle_max'])
    close(r['kg'],legs[0]['kg'][0],.01)
    if not r['flags']:
        close(j,r['objective_kWh'])
        close(r['distance_m'],102000,1.)
        assert r['feasible'] == (r['kg']<=5670 and min(u)>=0 and max(u)<=1 and r['min_soc']>=.65)


def avg(seq):
    a = [v for v in seq if v is not None]
    return mean(a) if a else None


def summarize(init, active, limit):
    inc = None
    history = []
    for v in init + [p['J'] if p['feasible'] else None for p in active]:
        if v is not None and (inc is None or v<inc):
            inc = v
        history.append(inc)
    assert len(history) == limit
    selected = [p for p in active if p['status']=='complete' and p.get('forecast')]
    first = next((i+1 for i,v in enumerate(history) if v is not None),None)
    return dict(hit=int(inc is not None),first=first,init_hit=int(history[11] is not None),
                J12=history[11],J18=history[17],J24=history[23] if limit>=24 else None,
                early18=mean(history[12:18]) if history[12] is not None else None,
                early=mean(history[12:24]) if limit>=24 and history[12] is not None else None,
                best=inc,active=len(active),ok=sum(p['feasible'] for p in active),
                failed=sum(p['status']!='complete' for p in active),
                improvements=sum(x is not None and y<x for x,y in zip(history[11:],history[12:])),
                predicted=avg(p['forecast']['p_feasible'] for p in selected),
                brier=avg((p['forecast']['p_feasible']-p['feasible'])**2 for p in selected),
                sd=avg(p['forecast']['sd_J'] for p in selected),
                rmse=math.sqrt(mean((p['J']-p['forecast']['pred_J'])**2 for p in selected)) if selected else None,
                coverage=avg(abs(p['J']-p['forecast']['pred_J'])<=1.96*p['forecast']['sd_J']
                             for p in selected))


def online(root, last, replay=False):
    meta = read(root/'manifest.json')
    expected = extension_meta() if 'P1' in meta['methods'] else manifest(meta['seeds'],meta['methods'])
    job = c.job
    if 'height' in meta:
        expected = altitude.meta()
        job = altitude.job
    for key in expected.keys()-{'python','numpy','scipy'}:
        assert meta[key] == expected[key], key
    totals, trace = [], []
    for s in meta['seeds']:
        folder = root/str(s)
        start = []
        for i,x in enumerate(initial(s),1):
            d = read(folder/f'init_{i:02d}.json')
            check(d)
            assert d['row']['design']==x and d['job']==job(x,f'init_{i:02d}')
            start.append(d)
        for m in meta['methods']:
            rows = [d['row'] for d in start]
            active = []
            raw = start.copy()
            for i in range(13,last+1):
                name = f'{m}_{i:02d}'
                d = read(folder/(name+'.json'))
                check(d)
                row = d['row']
                x = row['design']
                assert d['job']==job(x,name) and all(r['design']!=x for r in rows)
                fc = d['detail'].get('forecast',{})
                if fc:
                    assert fc['incumbent']==min((r['objective'] for r in rows if r['feasible']),default=None)
                    close(fc['utility']*fc['usability'],d['detail']['score'])
                if replay:
                    decision, detail = decide(m,rows,s)
                    assert decision==x, (s,m,i)
                    for k, v in fc.items():
                        if isinstance(v,float):
                            close(detail['forecast'][k],v,1.e-6)
                rows.append(row)
                raw.append(d)
                a = dict(J=row['objective'],feasible=row['feasible'],status=row['status'])
                active.append(dict(a,forecast=fc))
                trace.append(dict(seed=s,method=m,step=i,**a,**x,**row['constraints'],**fc,
                                  rho=d['detail'].get('residual_rho'),solve_seconds=d['seconds']))
            init = [r['objective'] if r['feasible'] else None for r in rows[:12]]
            res = summarize(init,active,last)
            winner = next((i for i,r in enumerate(rows) if r['feasible'] and r['objective']==res['best']),None)
            w = raw[winner]['result'] if winner is not None else {}
            res.update(winner_step=winner+1 if winner is not None else None,soc=w.get('min_soc'),
                       chem=raw[winner]['job']['chem'] if w else None,
                       soc_only=sum(d['result'].get('violations')==['soc'] for d in raw[12:]),
                       nmc=sum(d['job']['chem']=='nmc' for d in raw[12:]))
            for key, threshold, label in [('min_soc',.655,'soc655'),('min_soc',.66,'soc660'),
                                           ('terminal_soc_proxy',.65,'terminal_only'),
                                           ('common_heat_soc_proxy',.65,'common_heat')]:
                def qualifies(r):
                    return not r['flags'] and r[key]>=threshold and r['kg']<=5670 and (
                        0<=r['throttle_min']<=r['throttle_max']<=1)
                res[label] = min((d['result']['objective_kWh'] for d in raw if qualifies(d['result'])),default=None)
            totals.append(dict(seed=s,method=m,budget=last,**res))
    return totals, trace


def pools(folder):
    allrows = []
    @lru_cache(1)
    def data(*args):
        return records(*args)
    for suite in ('archive','synthetic'):
        payload = read(folder/(suite+'.json'))
        recipes = tasks(suite)
        recipes += [t[:-1]+('P1',) for t in recipes if t[-1]=='S1']
        payload += read(folder/(suite+'_profile.json'))
        for recipe, run in zip(recipes,payload,strict=True):
            case,km,h,s,m = recipe
            assert (run['case'],run['km'],run['height'],run['seed'],run['method'])==recipe
            init, probes = data(case,km,h,s)
            assert run['init']==[r['objective'] if r['feasible'] else None for r in init]
            opt = min((r['objective'] for r in init+probes if r['feasible']),default=None)
            if opt is not None:
                close(opt,run['optimum'])
            else:
                assert run['optimum'] is None
            assert len({t['index'] for t in run['trace']})==12
            for i,t in enumerate(run['trace'],13):
                assert 0<=t['index']<len(probes) and t['step']==i
                ref = probes[t['index']]
                assert ref['status']==t['status'] and ref['feasible']==t['feasible']
                if t['J'] is None:
                    assert ref['objective'] is None
                else:
                    close(t['J'],ref['objective'])
            r = summarize(run['init'],run['trace'],24)
            gap = r['best']-opt if r['hit'] else None
            allrows.append(dict(case=case,km=km,height=h,seed=s,method=m,optimum=opt,gap=gap,**r))
    return allrows


def grouped(rows,keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return [(dict(zip(keys,ids)),g) for ids,g in groups.items()]


def summary(rows,keys):
    out = []
    for key,g in grouped(rows,keys):
        sums = {k:sum(r[k] for r in g) for k in ('init_hit','hit','ok','active','failed','improvements')}
        means = {k:avg(r[k] for r in g) for k in ('early','J24','best','brier','predicted','sd','rmse','coverage')}
        out.append(dict(**key,n=len(g),**sums,ok_fraction=sums['ok']/sums['active'],
                        n_early=sum(r['early'] is not None for r in g),
                        mean_gap_hits=avg(r.get('gap') for r in g),**means))
    return out


def physics(root):
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        def raw(name):
            return json.loads(z.read(name))['result']
        def ref(seed,m):
            candidates = [raw(f'seed_{seed}/{m if i>12 else "init"}_{i:02d}.json') for i in range(1,49)]
            return min((r for r in candidates if r['feasible']),key=lambda r:r['objective_kWh'])
        out = []
        jobs = [(root/'physics',job,x) for job,x in cases()]
        for folder,job,x in jobs.copy():
            if job['uid'].startswith('grid_'):
                for name,tag in [('static_trim','trim'),('wing','wing95'),('wing','wing105')]:
                    jobs.append((root/name,c.job(x,job['uid'].replace('grid_',tag+'_')),x))
        for folder,job,x in jobs:
            uid = job['uid']
            d = read(folder/(uid+'.json'))
            assert d['job']==job
            check(d)
            r = d['result']
            t = d.get('trim',{})
            if t:
                assert d['trim_valid'] and set(t)==set(r['segments'])
            base = None
            if uid.startswith('check'):
                base = raw(uid[6:17]+'/'+uid[18:]+'.json')
            elif not uid.startswith('pair'):
                _,seed,m = uid.split('_')
                base = ref(seed,m)
            if uid.startswith('wing'):
                close(r['wing_kg'],base['wing_kg']*d['detail']['wing_factor'],.001)
            out.append(dict(id=uid,J=r['objective_kWh'],feasible=r['feasible'],soc=r['min_soc'],
                            errors=','.join(r['flags']),kg=r['kg'],wing_kg=r['wing_kg'],
                            cap=r['capacity_kWh'],heat=r['heat_kWh'],terminal_soc=r['terminal_soc_proxy'],
                            common_heat_soc=r['common_heat_soc_proxy'],base_J=base['objective_kWh'] if base else None,
                            delta_J=r['objective_kWh']-base['objective_kWh'] if base and not r['flags'] else None,
                            base_soc=base['min_soc'] if base else None,
                            elevator_deg=max((abs(v) for a in t.values() for v in a['elevator_deg']),default=None),
                            My_Nm=max((abs(v) for a in t.values() for v in a['moment_Nm']),default=None)))
    return out


def shortlist(root):
    options=[]
    for name,i,x,j,soc in recommendations():
        d=read(root/'buffer'/(name+'.json'))
        assert d['job']==c.job(x,name) and d['trim_valid'] and d['step']==i
        close(d['nominal_J'],j)
        close(d['nominal_soc'],soc)
        check(d)
        ref=read(root/'static_trim'/(name.replace('buffer','trim')+'.json'))
        a,b=ref['result'],d['result']
        winner=min(((r['objective_kWh'],lab) for r,lab in [(a,'nominal'),(b,'buffer')]
                    if r['feasible']),default=(None,None))
        options.append(dict(case=name,step=i,nominal_J=j,nominal_soc=soc,trim_J=b['objective_kWh'],
                            trim_soc=b['min_soc'],trim_feasible=b['feasible'],
                            primary_J=a['objective_kWh'],primary_soc=a['min_soc'],
                            primary_feasible=a['feasible'],recommended=winner[1],J=winner[0]))
    return options


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source',type=Path,help='Unpacked data root')
    ap.add_argument('tables',type=Path)
    ap.add_argument('--replay',action='store_true',help='Re-run each online decision, without simulation')
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions are required')
    root,out=args.source,args.tables
    if out.resolve().is_relative_to(C10):
        raise ValueError('Protect C10')
    for s in (831000,832000):
        for i in range(1,13):
            path = f'{s}/init_{i:02d}.json'
            assert (root/'C2'/path).read_bytes()==(root/'controls'/path).read_bytes()==(root/'extension'/path).read_bytes()
    rows,trace = [],[]
    for name,n in [('C2',48),('controls',24),('extension',24)]:
        a,b=online(root/name,n,args.replay)
        rows.extend(a)
        trace.extend(b)
    export(out,'online',rows)
    export(out,'online_summary',summary(rows,['method','budget']))
    export(out,'decisions',trace)
    alt,alttrace=online(root/'altitude',18,args.replay)
    export(out,'altitude',alt)
    export(out,'altitude_decisions',alttrace)
    poolrows=pools(root/'pools')
    export(out,'pool_runs',poolrows)
    export(out,'pool_summary',summary(poolrows,['case','km','method']))
    export(out,'physics',physics(root))
    export(out,'shortlist',shortlist(root))
    print(f'OK. Verified {len(trace)+len(alttrace)} active flights, 36 shared initial flights, 52 sensitivity/check flights and {len(poolrows)} pool runs.')


if __name__=='__main__':
    main()
