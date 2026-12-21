"""Cold-start paired demo. Run as python -B -u -m experiments.cold_demo."""
import csv, hashlib, json, msvcrt, os, sys, time
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import psutil
from experiments.five_v1 import ROOT, AIR, black, heuristic, worker, save
from experiments.cold_first import models

OUT = ROOT/'results'/'cold_demo'
PHYS = {'AACBO':'cold', 'PhysicsShared':'shared', 'PhysicsResidual':'residual', 'PhysicsIndependent':'private'}
METHODS = [*PHYS, 'BO','MixedBO','GA','Random']
REV = 'v1-cold-demo-1'


def online(base):
    from aacbo import Graph, Learned
    import numpy as np
    class Standardized(Graph):
        def fit(self, history, draws, seed, **kwargs):
            # Express the zero-mean unit GP in original units, so constraint thresholds stay at zero.
            scaled = {}
            for name, spec in self.specs.items():
                y = [r['values'][name] for r in history if r['status']=='complete']
                assert len(y)>=4
                sd = float(np.std(y))
                scaled[name] = replace(spec,mean=float(np.mean(y)),sd=sd if sd>1e-12 else 1.)
            paths = {b:[scaled[n.name] if isinstance(n,Learned) else n for n in path]
                     for b,path in self.paths.items()}
            return Graph(self.space,paths,self.objective,self.constraints).fit(history,draws,seed,**kwargs)
    return Standardized(base.space,base.paths,base.objective,base.constraints)


@lru_cache(None)
def setup(t):
    from experiments.validate_v011 import data
    from experiments import mechanism_v017 as m
    assert t in AIR or t in m.TASKS
    base,pts,bank,lookup,obs,valid = data(t) if t in AIR else m.data(t)
    dims = base.space.branches
    first = next(iter(dims.values()))
    domain = (tuple((b,d['parallel']) for b,d in dims.items()),first['speed'],first['climb'])
    gs = models(domain,t if t in AIR else 100)
    graphs = {k:gs[v] for k,v in PHYS.items()}
    graphs.update(BO=online(black(gs['cold'],False)),MixedBO=online(black(gs['cold'],True)))
    genes = [(list(dims).index(p['branch']),*(dims[p['branch']][k].index(p[k]) for k in ('parallel','speed','climb'))) for p in pts]
    assert len(set(genes))==len(pts)==len(lookup)==len(bank) and valid
    assert all(lookup[base.space.key(p)]==i for i,p in enumerate(pts))
    return graphs,pts,bank,lookup,obs,valid,genes


def block(job):
    from aacbo import Config,Optimizer
    t,seed = job
    graphs,pts,bank,lookup,obs,valid,genes = setup(t)
    cfg = Config(initial=4,seed=seed,budget=16,draws=128,refine=0,strata_limit=max(80,len(pts)//2))
    runs = {}
    for name in METHODS:
        if name in graphs:
            g = graphs[name]
            opt = Optimizer(g,cfg,revision=REV)
            def evaluate(p,j):
                i = lookup[g.space.key(p)]
                if name in PHYS:
                    return bank[i]
                return dict(values={k:obs[i][k] for k in ('energy','reserve','throttle_excess')})
            opt.run(evaluate)
            ids = [lookup[g.space.key(r['design'])] for r in opt.history]
            for k,(i,r) in enumerate(zip(ids,opt.history)):
                assert r['detail']['candidates']==len(pts)-k and r['feasible']==(i in valid) and abs(r['objective']-obs[i]['energy'])<1e-9
            if name=='AACBO':
                initial=ids[:4]
        else:
            ids=heuristic(initial,genes,obs,seed,name=='GA',graphs['AACBO'].constraints)
        assert ids[:4]==initial and len(ids)==len(set(ids))==16
        runs[name]=dict(ids=ids,values=[valid.get(i) for i in ids],energy=[obs[i]['energy'] for i in ids])
    return dict(task=t,seed=seed,best=min(valid.values()),runs=runs)


def export(files,path):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream)
        writer.writerow('suite task seed method step candidate energy_kWh feasible best_feasible_kWh optimum_kWh gap_pct reached_target exact first_hit'.split())
        for f in files:
            b=json.loads(f.read_text());t=b['task'];opt=b['best']
            assert set(b['runs'])==set(METHODS)
            for name,r in b['runs'].items():
                best=None
                hit=next((j for j,v in enumerate(r['values'],1) if v is not None and v<=1.005*opt),17)
                for j,(i,v,e) in enumerate(zip(r['ids'],r['values'],r['energy'],strict=True),1):
                    if v is not None:best=v if best is None else min(v,best)
                    writer.writerow(['air' if t in AIR else 'stress',t,b['seed'],name,j,i,e,int(v is not None),best,opt,None if best is None else (best-opt)*100/opt,int(j>=hit),int(best is not None and best<=opt+1e-8),hit])
    tmp.replace(path)


def main():
    from experiments.launch_v010 import bind
    OUT.mkdir(exist_ok=True)
    lock=open(OUT/'running.lock','a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    bind(REV)
    os.environ['FIVE_CPUS']=','.join(map(str,psutil.Process().cpu_affinity()))
    from experiments import mechanism_v017 as m
    tasks=(*AIR,*m.TASKS)
    jobs=[(t,s) for s in m.SEEDS for t in tasks]
    paths={j:OUT/f'block_{j[0]}_{j[1]}.json' for j in jobs}
    if '--check' in sys.argv:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            for t in tasks:setup(t)
            for t in (110,'mixed_constraints'):
                b=block((t,4100))
                if t in AIR:
                    with (OUT.parent/'cold_first.csv').open() as f:
                        row=next(r for r in csv.DictReader(f) if r['km']==str(t) and r['seed']=='4100')
                    for name,key in PHYS.items():assert b['runs'][name]['ids'][4]==int(row['id_'+key])
                f=Path(tmp)/'sample.json';save(f,b);dest=f.with_suffix('.csv');export([f],dest)
                assert len(dest.read_text().splitlines())==129
                print('OK',t)
        return
    files=[*ROOT.glob('aacbo/*.py'),*[ROOT/'experiments'/f'{n}.py' for n in ('cold_demo','five_v1','cold_first','mechanism_v017','validate_v011','residual')],*[ROOT/'examples'/f'{n}.py' for n in ('aacbo_v1','layer2_otter','residual_otter','trend_otter','otter')]]
    manifest=dict(version=REV,methods=METHODS,tasks=list(tasks),seeds=list(m.SEEDS),total=len(jobs),initial=4,budget=16,draws=128,scale='quadratic',standardize='observed only per step',sha={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    path=OUT/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==manifest
    else:save(path,manifest)
    todo=[j for j in jobs if not paths[j].exists()]
    with ProcessPoolExecutor(2,initializer=worker) as pool:
        pending={pool.submit(block,j):j for j in todo}
        for k,f in enumerate(as_completed(pending),len(jobs)-len(todo)+1):
            j=pending[f];save(paths[j],f.result())
            print(time.strftime('%H:%M:%S'),f'{k}/{len(jobs)}',*j,flush=True)
    export(paths.values(),OUT/'trajectories.csv')
    print('COMPLETE',len(jobs),flush=True)

if __name__=='__main__':main()
