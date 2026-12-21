import sys,os,json,time,hashlib,msvcrt
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import psutil
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'v1_five'
AIR=(98,100,101,106,110,112)
METHODS=('AACBO','BO','MixedBO','Random','GA')


def worker():
    import multiprocessing as mp
    cpu=int(os.environ['FIVE_CPUS'].split(',')[(mp.current_process()._identity[0]-1)%2])
    p=psutil.Process()
    p.cpu_affinity([cpu]);p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert p.cpu_affinity()==[cpu]
    print('worker',p.pid,'CPU',cpu,'below normal',flush=True)


def black(g,mixed):
    from aacbo import Known,Learned,Graph
    paths={}
    for b,d in g.space.branches.items():
        nodes=[]
        for k in ('parallel','speed','climb'):
            lo,hi=(min(d[k]),max(d[k])) if mixed else g.space.bounds[k]
            nodes.append(Known(k+'_n',(k,),lambda x,a=lo,z=hi:(x-a)/(z-a)))
        if not mixed:
            nodes.append(Known('type_n',('parallel',),lambda p,b=b:float(b=='lfp')))
        keys=tuple(n.name for n in nodes)
        for name,mu,sd in [('energy',80.,20.),('reserve',0.,.2),('throttle_excess',-.2,.25)]:
            nodes.append(Learned(name,keys,(.5,)*len(keys),mu,sd,rho='auto' if mixed else 1.))
        paths[b]=nodes+[n for n in g.paths[b] if n.name in ('mass','overweight')]
    return Graph(g.space,paths,g.objective,g.constraints)


@lru_cache(None)
def setup(task):
    from experiments import mechanism_v017 as m
    from experiments.validate_v011 import data
    from examples.aacbo_v1 import aircraft_graph,designs
    assert task in AIR or task in m.TASKS
    base,pts,bank,lookup,obs,valid=data(task) if task in AIR else m.data(task)
    dims=base.space.branches
    first=next(iter(dims.values()))
    domain=(tuple((b,d['parallel']) for b,d in dims.items()),first['speed'],first['climb'])
    g=aircraft_graph(task if task in AIR else 100,domain)
    assert len(pts)==len(lookup)==len(bank)==len(designs(domain)) and valid
    graphs={'AACBO':g,'BO':black(g,False),'MixedBO':black(g,True)}
    genes=[]
    for i,p in enumerate(pts):
        assert lookup[g.space.key(p)]==i
        d=dims[p['branch']]
        genes.append((list(dims).index(p['branch']),*(d[k].index(p[k]) for k in ('parallel','speed','climb'))))
    assert len(set(genes))==len(pts)
    return graphs,pts,bank,lookup,obs,valid,genes


def heuristic(initial,genes,obs,seed,ga,scales):
    import random
    rng=random.Random(seed)
    ids=initial.copy();pop=ids.copy()
    sizes=[max(col)+1 for col in zip(*genes)]
    indices=dict(zip(genes,range(len(genes))))
    def rank(i):
        v=sum(max(0,obs[i][k]/s) for k,s in scales.items())
        return (v,obs[i]['energy'])
    while len(ids)<16:
        child=None
        if ga:
            for _ in range(50):
                a,b=[genes[min(rng.sample(pop,2),key=rank)] for _ in range(2)]
                code=tuple(rng.randrange(n) if rng.random()<.25 else rng.choice([x,y]) for x,y,n in zip(a,b,sizes))
                j=indices[code]
                if j not in ids:
                    child=j;break
        if child is None:child=rng.choice([j for j in range(len(genes)) if j not in ids])
        ids.append(child)
        if ga:pop=sorted(pop+[child],key=rank)[:4]
    return ids


def block(job):
    from aacbo import Config,Optimizer
    from examples.aacbo_v1 import VERSION
    task,seed=job
    graphs,pts,bank,lookup,obs,valid,genes=setup(task)
    cfg=Config(initial=4,seed=seed,budget=16,draws=128,refine=0,strata_limit=max(80,len(pts)//2))
    runs={};best=min(valid.values())
    for name in METHODS:
        start=time.perf_counter()
        if name in graphs:
            g=graphs[name];opt=Optimizer(g,cfg,revision=VERSION)
            def evaluate(p,j):
                i=lookup[g.space.key(p)]
                if name=='AACBO':return bank[i]
                return dict(values={k:obs[i][k] for k in ('energy','reserve','throttle_excess')})
            opt.run(evaluate)
            ids=[lookup[g.space.key(r['design'])] for r in opt.history]
            for k,(i,r) in enumerate(zip(ids,opt.history)):
                assert r['detail']['candidates']==len(pts)-k and r['feasible']==(i in valid) and abs(r['objective']-obs[i]['energy'])<1e-9
            if name=='AACBO':initial=ids[:4]
        else:ids=heuristic(initial,genes,obs,seed,name=='GA',graphs['AACBO'].constraints)
        assert ids[:4]==initial and len(ids)==len(set(ids))==16
        vals=[valid.get(i) for i in ids]
        hit=next((j for j,x in enumerate(vals,1) if x is not None and x<=1.005*best),17)
        runs[name]=dict(ids=ids,values=vals,hit=hit,seconds=time.perf_counter()-start)
    return dict(task=task,seed=seed,n=len(pts),feasible=len(valid),best=best,runs=runs)


def save(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False),'utf8');tmp.replace(p)


def main():
    from experiments.launch_v010 import bind
    OUT.mkdir(exist_ok=True)
    lock=open(OUT/'running.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    bind('AACBO-1.0.0 five methods')
    os.environ['FIVE_CPUS']=','.join(map(str,psutil.Process().cpu_affinity()))
    from experiments import mechanism_v017 as m
    tasks=(*AIR,*m.TASKS)
    jobs=[(t,s) for s in m.SEEDS for t in tasks]
    if '--check' in sys.argv:
        for t in tasks:setup(t)
        for t in (98,m.TASKS[0]):print(t,block((t,4100))['n'])
        return
    files=[*ROOT.glob('aacbo/*.py'),Path(__file__),*[ROOT/'examples'/f'{n}.py' for n in ('aacbo_v1','layer2_otter','residual_otter','trend_otter','otter')],ROOT/'experiments/mechanism_v017.py']
    manifest=dict(commit='ef659cf',tasks=list(tasks),methods=list(METHODS),seeds=list(m.SEEDS),total=len(jobs),sha={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    path=OUT/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==manifest
    else:save(path,manifest)
    def target(j):return OUT/f'block_{j[0]}_{j[1]}.json'
    todo=[j for j in jobs if not target(j).exists()]
    with ProcessPoolExecutor(2,initializer=worker) as pool:
        pending={pool.submit(block,j):j for j in todo}
        for k,f in enumerate(as_completed(pending),len(jobs)-len(todo)+1):
            j=pending[f];save(target(j),f.result())
            print(time.strftime('%H:%M:%S'),f'{k}/{len(jobs)}',*j,flush=True)
    print('COMPLETE',len(jobs),flush=True)

if __name__=='__main__':main()
