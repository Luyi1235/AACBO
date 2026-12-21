from experiments.launch_v010 import bind
if __name__=='__main__':bind('SMO inputs only')
import numpy as np, scipy, json, hashlib, csv, math, itertools, sys
from scipy.stats import qmc
from pathlib import Path
from examples.otter import CELLS
from examples.aacbo_v1 import designs, ROUTES
from experiments.compact_preflight import proposed
from examples.otter import parameters
P=Path(__file__).resolve().parent
OUT=P/'inputs';OUT.mkdir(exist_ok=True)
methods=['AACBO','Independent','Shared','Residual','HalfKernel','LearnRho','FNraw','Linear','BO','MixedBO','HierBO','GA','Random']
arch=['NMC1','NMC2','LFP1','LFP2']
missions=[(94,600),(104,600),(104,900),(114,900)]

def dump(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def packlist(b):return list(range(115,191,5)) if b=='nmc' else list(range(170,286,5))

def pool(seed,exponent):
    rows=[]
    for k,a in enumerate(arch):
        b=a[:3].lower();two=a[-1]=='2';packs=packlist(b)
        for u in qmc.Sobol(d=5 if two else 3,seed=seed+k,scramble=True).random_base2(exponent):
            p=packs[int(u[0]*len(packs))];v=round(55+19*u[1],4);c1=round(1.8+2.2*u[2],4)
            c2=round(1.2+1.8*u[3],4) if two else None
            f=round(.25+.5*u[4],5) if two else None
            # Stage order: higher climb rate first. No implicit second-stage variable for a single climb.
            if two and c1-c2<.25:continue
            if 4127.804798157522+p*120*1.42*CELLS[b][0]>5670:continue
            rows.append(dict(profile=a,chem=b,parallel=p,speed=v,climb1=c1,climb2=c2,switch_fraction=f))
    return rows

def project(x,L,H):
    v=x['speed'];c=x['climb1'];q=x['climb2'] or c;f=x['switch_fraction'] or 1
    climb=H*(f*math.sqrt((v/c)**2-1)+(1-f)*math.sqrt((v/q)**2-1))
    descent=H*math.sqrt((v/1.5)**2-1)
    return L*1000-5000-climb-descent

def balanced(seed,n):
    rows=pool(seed,11);out=[]
    for a in arch:
        part=[r for r in rows if r['profile']==a and all(project(r,L,H)>0 for L,H in missions)]
        assert len(part)>=n
        out+=part[:n]
    return out

def initial(pts,seed):
    rng=np.random.default_rng(seed);ids=[]
    for a in arch:
        ix=[i for i,r in enumerate(pts) if r['profile']==a]
        X=np.asarray([[pts[i][k] for k in ('parallel','speed','climb1','climb2','switch_fraction') if pts[i][k] is not None] for i in ix]);X=(X-X.min(0))/np.ptp(X,axis=0)
        i=int(rng.integers(len(ix)));selected=[i]
        for j in range(2):selected.append(int(np.argmax(np.min(((X[:,None,:]-X[selected])**2).sum(-1),axis=1))))
        ids.append([ix[j] for j in selected])
    return [int(i) for row in np.array(ids).T for i in rng.permutation(row)]

if __name__=='__main__':
    used=set();ledger=[];info=[]
    for key,seed,n in [('A',17100,512),('C',18100,128)]:
        pts=balanced(seed,n)
        for i,p in enumerate(pts):
            sig=tuple(p.values());assert sig not in used;used.add(sig)
            assert p['parallel']%5==0 and (p['climb2'] is None)==(p['profile'][-1]=='1')
        dump(key+'_candidates.csv',[dict(id=i,**p) for i,p in enumerate(pts)])
        for s in range(7100,7132):
            ids=initial(pts,s);assert len(ids)==len(set(ids))==12
            ledger.append(dict(group=key,seed=s,**{f'i{j+1}':v for j,v in enumerate(ids)}))
        for L,H in missions:
            info.append(dict(group=key,km=L,altitude=H,count=len(pts),min_cruise_m=round(min(project(p,L,H) for p in pts),1),n_single=sum(p['climb2'] is None for p in pts)))
    dump('initial.csv',ledger);dump('geometry.csv',info)
    bank=[parameters(p,km) for km in ROUTES for p in designs()]
    assert bank==list(proposed()) and len(bank)==320
    old=json.load(open(P.parent/'formal_v1/protocol.json'));assert old['grid_sha256']==hashlib.sha256(json.dumps(bank,sort_keys=True).encode()).hexdigest()
    B=list(csv.DictReader((P.parent/'formal_v1/initial.csv').open(encoding='utf-8-sig')));assert len(B)==128
    jobs=[]
    for group,conditions,seeds,init,budget in [('A',[f'{z}_{k}' for z in ('S','R','X') for k in range(1,5)],range(7100,7132),12,48),('B',ROUTES,range(6100,6132),4,16),('C',range(1,5),range(7100,7132),12,48)]:
        for t,s,m in itertools.product(conditions,seeds,methods):jobs.append(dict(group=group,task=t,seed=s,method=m,initial=init,budget=budget))
    dump('jobs.csv',jobs)
    plan=dict(date='2026-12-17',status='design_only',missions=missions,methods=methods,trajectories=len(jobs),logical_queries=sum(j['budget'] for j in jobs),unique_rcaide_BC=320+512*4,synthetic_truths=2048*12,numpy=np.__version__,scipy=scipy.__version__,python=sys.version,hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.glob('*.csv'))})
    (OUT/'manifest.json').write_text(json.dumps(plan,indent=2),'utf8');print(plan['trajectories'],plan['logical_queries'],info[-4:])
