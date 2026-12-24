"""Frozen-history diagnostic only. Run from repository root, never during confirmation."""
import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from copy import copy
from concurrent.futures import ProcessPoolExecutor

ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path[:0]=[str(ROOT),str(ROOT/'base')]
from confirm12.worker import check,run_one,startup
from v15.search import propose,fit,score,make_menu,ranking,details,np
from v14.search import propose as old
from v13.linked import KEYS

SHA='d2d4527bc5de29b0e9f6b249f6324aad67a07053682b12bb0ce04a9e3c326b10'
SEEDS=range(1451000,1463000,1000)
ARMS=['V15','Within','Energy','All','FixedNoise']
def key(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:20]

def diagnose(h,seed,points):
    seq=int(np.random.default_rng([seed,len(h),1400]).integers(2**31))
    _,hh,b,base=fit(h,seq,'Adaptive')
    _,_,_,pooled=fit(h,seq,'All')
    rows=[]
    for i in range(-1,5):
        p=copy(base)
        p.choice=base.choice[:]
        if i==4:p=pooled
        if 0<=i<4:p.choice[i]=pooled.choice[i]
        t=score(p,points,hh,b)
        label='V15' if i<0 else ('All' if i==4 else KEYS[i])
        rows.append(dict(model=label,CEI_V15_point=np.exp(t[0,0]),CEI_All_point=np.exp(t[1,0]),
                         first=['V15','All'][ranking(t)[0]]))
        if i==1:
            menu,T,_,_=make_menu(p,hh,b,seed,'V15')
            j=int(ranking(T)[0])
            intervention=(menu[j],details(p,T,j,b))
    return rows,intervention

def write(folder,name,rows):
    with (folder/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--solver',type=Path)
    parser.add_argument('--workers',type=int,choices=range(1,13),default=6)
    a=parser.parse_args()
    if not __debug__:raise RuntimeError('Run without -O')
    with a.archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    a.out.mkdir(parents=True,exist_ok=True)
    jobs={};policies=[]
    with zipfile.ZipFile(a.archive) as z:
        def row(s,n):
            return json.loads(z.read(f'raw/{s}/'+('init' if n<=12 else 'V14')+f'_{n:02}.json'))
        for s in SEEDS:
            h=[row(s,n)['row'] for n in range(1,37)]
            b=min(r['objective'] for r in h if r['feasible'])
            items={m:propose(m,h,s) for m in ARMS}
            if s==1459000:
                changes,items['terminal_only']=diagnose(h,s,[items[m][0] for m in ('V15','All')])
            # Read the baseline's next label only after building all proposals.
            baseline=row(s,37)
            assert old('V14',h,s)[0]==baseline['row']['design']
            policies.append((s,b,'V14',baseline['row']['design'],baseline['detail']['info'],baseline))
            for method,(x,info) in items.items():
                job=(a.cache/(key(x)+'.json'),x,'trial',None)
                assert jobs.setdefault(key(x),job)==job
                policies.append((s,b,method,x,info,None))
    print(len(jobs),'distinct queries beyond the archived V14 references',flush=True)
    if a.solver:
        with ProcessPoolExecutor(a.workers,initializer=startup,initargs=(a.solver.resolve(),)) as pool:
            list(pool.map(run_one,jobs.values()))
    verified={}
    for k,job in jobs.items():
        path=job[0]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==path.with_suffix('.sha256').read_text().strip()
        verified[k]=check(*job)
    rows=[]
    for s,b,m,x,info,original in policies:
        d=original if original is not None else verified[key(x)]
        r=d['row'];z=d['result']
        assert r['status']=='complete'
        gain=max(0.,b-r['objective']) if r['feasible'] else 0.
        rows.append(dict(seed=s,method=m,point=key(x),**x,pred_kWh=info['pred_J'],pred_soc=info['pred_soc'],
            kg=z['kg'],throttle_min=z['throttle_min'],throttle_max=z['throttle_max'],
            measured_kWh=r['objective'],min_soc=z['min_soc'],feasible=r['feasible'],before_kWh=b,
            after_kWh=b-gain,saved_Wh=1000*gain))
    write(a.out,'points.csv',rows)
    write(a.out,'ranking.csv',changes)
    summary=[]
    for arm in ['V14']+ARMS[1:]:
        def gains(method):
            return np.array([next(r['saved_Wh'] for r in rows if r['method']==method and r['seed']==s) for s in SEEDS])
        g=gains(arm);v=gains('V15');d=v-g
        boot=np.random.default_rng(86377).choice(d,(20000,len(d))).mean(axis=1)
        w=int(sum(d>.1));l=int(sum(d<-.1))
        summary.append(dict(reference=arm,mean_V15_Wh=v.mean(),mean_reference_Wh=g.mean(),
            paired_Wh=d.mean(),median_Wh=np.median(d),wins=w,ties=len(d)-w-l,losses=l,
            low95=np.quantile(boot,.025),high95=np.quantile(boot,.975),
            min_leave_one_out=(d.sum()-d.max())/(len(d)-1),max_leave_one_out=(d.sum()-d.min())/(len(d)-1)))
    write(a.out,'summary.csv',summary)
if __name__=='__main__':main()
