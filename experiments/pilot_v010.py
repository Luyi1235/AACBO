"""Pre-experiments for v0.10. Use run_v010.cmd, including for preflight."""
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import lru_cache
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from aacbo import Config, Optimizer
from examples.grid_v07 import response
from examples.otter import ROOT, parameters, problem
from examples.trend_otter import trend_graph
from experiments.compact_preflight import proposed, signature

OUT = ROOT/"results/pilot_v010"
KM = (100,110)
PACKS = {"nmc":(125,140,155,175),"lfp":(180,195,215,235)}
MATCHED = {"nmc":(125,150,175),"lfp":(200,240,280)}
SPEED, CLIMB = (58.,61.5,65.,68.5),(2.3,2.7)
CASES = ("same","offset","large_offset","loss","shape","local")
SEEDS = range(2100,2124)
MAIN = ("adaptive","private","shared","grouped")
SETTINGS = {"main":(4,128,MAIN),"ablation":(4,128,("equal","binary","v09")),
            "init6":(6,128,MAIN),"draw64":(4,64,MAIN),"draw256":(4,256,MAIN)}


def grid(packs):
    return [dict(branch=b,parallel=p,speed=v,climb=h) for b,levels in packs.items()
            for p,v,h in product(levels,SPEED,CLIMB)]


FLIGHTS = grid(PACKS)


def limit():
    mask = int(os.environ["AACBO_CPU_MASK"])
    kernel = ct.windll.kernel32
    handle = ct.c_void_p(-1)
    current,system = ct.c_size_t(),ct.c_size_t()
    if (mask.bit_count()!=2 or not kernel.SetProcessAffinityMask(handle,ct.c_size_t(mask))
            or not kernel.SetPriorityClass(handle,0x4000)
            or not kernel.GetProcessAffinityMask(handle,ct.byref(current),ct.byref(system))
            or current.value!=mask):
        raise RuntimeError("Two-CPU binding failed")
    threadpool_limits(1)
    return current.value


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=True),encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def preflight():
    limit()
    designs = [parameters(p,k) for k,p in product(KM,FLIGHTS)]
    keys = {signature(d) for d in designs}
    reserved = set(map(signature,proposed()))
    if (len(keys)!=len(designs) or len(keys)!=128 or len(reserved)!=320 or keys&reserved
            or min(d["distance"] for d in designs)<=0):
        raise ValueError("Invalid flight grid or publication overlap")
    for f in (ROOT/"results").rglob("*.jsonl"):
        if OUT in f.parents:
            continue
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            d = json.loads(line).get("design")
            if isinstance(d,dict) and {"plane","distance","speed"}<=d.keys() and signature(d) in keys:
                raise ValueError(f"Historical overlap: {f}")
    print("Preflight: 128 unique designs, no historical or reserved overlap.",flush=True)


def manifest():
    files = [*sorted((ROOT/"aacbo").glob("*.py")),Path(__file__),
             ROOT/"examples/trend_otter.py",ROOT/"examples/otter.py",ROOT/"examples/grid_v07.py",
             ROOT/"experiments/electric.py",ROOT/"experiments/campaign.py",ROOT/"experiments/atr.py"]
    d = dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
             hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
             seeds=list(SEEDS),cases=list(CASES),missions=list(KM),grid=FLIGHTS,settings=SETTINGS)
    path = OUT/"manifest.json"
    if not path.exists():
        write(path,d)
    elif read(path)!=json.loads(json.dumps(d)):
        raise RuntimeError("Code, environment or plan changed. Do not mix experiments.")


def native_import():
    sys.path.insert(0,str(ROOT/"experiments"))
    from electric import record
    limit()
    return record


def solve(job):
    km,i = job
    path = OUT/f"native{km}"/f"{i:03}.jsonl"
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        # The upstream recorder appends, so never let it append to a checkpoint.
        with TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp)/path.name
            native_import()(temp,**parameters(FLIGHTS[i],km))
            data = read(temp)
            if data["design"]!=parameters(FLIGHTS[i],km):
                raise ValueError(temp)
            temp.with_suffix(".log").replace(path.with_suffix(".log"))
            temp.replace(path)
    return response(km,i,grid=FLIGHTS,out=OUT).get("status","complete")


def synthetic(case,p):
    # Equal total mass at matched pack indices. Coefficients generate data only.
    branch = p["branch"]
    mass = 4127.804798157522+120*1.42*p["parallel"]*(.048 if branch=="nmc" else .030)
    s = p["speed"]/63.
    t = 26*s**2+49*(mass/5350/s)**2+190*(s-1)**2+.2*(p["climb"]-2.5)
    if branch=="lfp":
        t += {"same":0.,"offset":.05,"large_offset":1.,"loss":0.,
              "shape":65*(s-1),"local":-4.*np.exp(-((p["speed"]-61.5)/1.8)**2)}[case]
    loss = .65*(t/75.)**2*s
    if case in ("loss","shape","local") and branch=="lfp":
        loss *= 2.
    return dict(values=dict(terminal=float(t),gap=float(loss),soc_delta=0.,
                            throttle_excess=-.3+.2*(s-1)))


@lru_cache(None)
def case_data(label):
    flight = label in KM
    packs = PACKS if flight else MATCHED
    base = problem("private",grid=True,domain=(packs.items(),SPEED,CLIMB))
    points = grid(packs)
    bank = ([response(label,i,grid=points,out=OUT) for i in range(len(points))] if flight
            else [synthetic(label,p) for p in points])
    lookup = {base.space.key(p):i for i,p in enumerate(points)}
    obs = {i:base.observed(points[i],r["values"]) for i,r in enumerate(bank) if "values" in r}
    valid = {i:o["energy"] for i,o in obs.items() if all(o[k]<=0 for k in base.constraints)}
    graphs = {m:trend_graph(base,label if flight else 100,m,basis="free")
              for m in (*MAIN,"equal","binary")}
    graphs["v09"] = trend_graph(base,label if flight else 100)
    return graphs,points,bank,lookup,obs,valid


def probe(graph,points,bank,seed):
    # Matched flight inputs; reserve a disjoint test set of mass/speed/climb pairs.
    n = len(points)//2
    perm = np.random.default_rng(seed).permutation(n).tolist()
    result = {}
    for count in (2,4,6):
        train = [i+j for i in perm[:count] for j in (0,n)]
        hist = [dict(design=points[i],status="complete",values=bank[i]["values"]) for i in train]
        post = graph.fit(hist,128,seed)
        pred = {}
        for j in (0,n):
            ids = [i+j for i in perm[6:]]
            samples = post.sample([points[i] for i in ids])
            for k in ("terminal","gap","energy"):
                pred.setdefault(k,[]).append(samples[k].mean(axis=1))
        errors = {}
        for k,(a,b) in pred.items():
            def y(i):
                v = bank[i]["values"]
                return v["terminal"]+v["gap"] if k=="energy" else v[k]
            truth = np.array([[y(i+j) for i in perm[6:]] for j in (0,n)])
            errors[k] = dict(mae=float(np.abs(np.array([a,b])-truth).mean()),
                             contrast_mae=float(np.abs(b-a-(truth[1]-truth[0])).mean()))
        result[count] = dict(errors=errors,train=train,
                             weights={k:post.models[k].structure for k in ("terminal","gap")})
    return result


def replay(label,seed,setting):
    graphs,points,bank,lookup,obs,valid = case_data(label)
    initial,draws,modes = SETTINGS[setting]
    cfg = Config(seed=seed,budget=12,initial=initial,draws=draws,refine=0)
    best = min(valid.values(),default=None)
    runs = {}
    for mode in modes:
        graph = graphs[mode]
        opt = Optimizer(graph,cfg,revision="v010-pilot")
        opt.run(lambda p,i:bank[lookup[graph.space.key(p)]])
        ids = [lookup[graph.space.key(row["design"])] for row in opt.history]
        if not runs:
            start = ids[:initial]
        if (ids[:initial]!=start or len(set(ids))!=cfg.budget or
                any(r["detail"]["candidates"]!=len(points)-i for i,r in enumerate(opt.history))):
            raise ValueError("Mismatched initial points, duplicates or incomplete enumeration")
        values = [valid.get(i) for i in ids]
        if values!=[r["objective"] if r["feasible"] else None for r in opt.history]:
            raise ValueError("Invalid feasibility or objective")
        def hit(tol):
            if best is None:
                return None
            return next((j for j,v in enumerate(values,1)
                         if v is not None and v<=best*(1+tol)+1e-9),cfg.budget+1)
        run = runs[mode] = dict(ids=ids,values=values,within005=hit(.005),exact=hit(0),
                                failures=sum(i not in obs for i in ids),
                                seconds=sum(r["selection_s"] for r in opt.history))
        if mode=="adaptive":
            run["structures"] = [r["detail"]["structures"] for r in opt.history[initial:]]
        if label in CASES:
            run["probe"] = probe(graph,points,bank,seed)
    return dict(label=label,seed=seed,setting=setting,optimum=best,initial=initial,draws=draws,
                feasible=len(valid),failed=len(points)-len(obs),runs=runs)


def checkpoint(job):
    path,label,seed,setting = job
    if not path.exists():
        write(path,replay(label,seed,setting))
    row = read(path)
    if ((row["label"],row["seed"],row["setting"])!=(label,seed,setting) or
            set(row["runs"])!=set(SETTINGS[setting][2])):
        raise ValueError(f"Incompatible checkpoint: {path}")
    if setting!="main":
        other = read(OUT/"stage2"/"main"/str(label)/path.name)
        ref = other["runs"]["adaptive"]["ids"][:4]
        if any(r["ids"][:4]!=ref for r in row["runs"].values()):
            raise ValueError("Stage 3 is not paired with stage 2")
    return len(row["runs"])


def execute(stage):
    if stage==3 and not (OUT/"stage2/DONE.json").exists():
        raise RuntimeError("Run stage 2 first.")
    labels = CASES if stage==1 else KM
    settings = list(SETTINGS)[1:] if stage==3 else ["main"]
    folder = OUT/f"stage{stage}"
    jobs = [(folder/s/str(k)/f"{seed}.json",k,seed,s)
            for s,k,seed in product(settings,labels,SEEDS)]
    total = 0
    with ProcessPoolExecutor(2,initializer=limit) as pool:
        for j,count in enumerate(pool.map(checkpoint,jobs),1):
            total += count
            if j%8==0 or j==len(jobs):
                print(f"Stage {stage}: {j}/{len(jobs)} paired blocks",flush=True)
    write(folder/"DONE.json",dict(blocks=len(jobs),trajectories=total))
    print(f"Stage {stage} DONE: {total} trajectories",flush=True)


def check():
    for label in CASES:
        graphs,pts,bank,_,obs,valid = case_data(label)
        n = len(pts)//2
        if not valid or any(abs(obs[i]["mass"]-obs[i+n]["mass"])>1e-8 for i in range(n)):
            raise ValueError(f"Invalid paired synthetic grid: {label}")
    with TemporaryDirectory() as d, ProcessPoolExecutor(2,initializer=limit) as pool:
        jobs = [(Path(d)/f"{c}.json",c,SEEDS[0],"main") for c in ("same","shape")]
        if list(pool.map(checkpoint,jobs))!=[4,4]:
            raise RuntimeError("Replay check failed")
        for job in jobs:
            path = job[0]
            before = path.stat().st_mtime_ns
            checkpoint(job)
            if path.stat().st_mtime_ns!=before:
                raise RuntimeError("Resume overwrote a checkpoint")
    check_archived()


def check_archived():
    """Exercise flight loading, pairing and resume without a new solver call."""
    from examples import grid_v08 as old
    global OUT,KM,PACKS,SPEED,CLIMB,FLIGHTS
    original = OUT,KM,PACKS,SPEED,CLIMB,FLIGHTS
    try:
        with TemporaryDirectory() as tmp:
            OUT = Path(tmp)
            KM,PACKS,SPEED,CLIMB,FLIGHTS = old.MISSIONS,old.PACKS,old.SPEED,old.CLIMB,old.GRID
            km = KM[0]
            folder = OUT/f"native{km}"
            folder.mkdir()
            for i in range(len(FLIGHTS)):
                path = old.OUT/f"native{km}"/f"{i:03}.jsonl"
                write(folder/path.name,read(path))
            for setting in SETTINGS:
                stage = 2 if setting=="main" else 3
                path = OUT/f"stage{stage}"/setting/str(km)/f"{SEEDS[0]}.json"
                checkpoint((path,km,SEEDS[0],setting))
    finally:
        OUT,KM,PACKS,SPEED,CLIMB,FLIGHTS = original
        case_data.cache_clear()


if __name__=="__main__":
    limit()
    native_import()
    if sys.argv[1]=="check":
        print("RCAIDE import OK.",flush=True)
    elif sys.argv[1]=="solve":
        jobs = list(product(KM,range(len(FLIGHTS))))
        with ProcessPoolExecutor(2,initializer=limit) as pool:
            states = list(pool.map(solve,jobs))
        print("Stage 2 MDA usable:",states.count("complete"),"/",len(jobs),flush=True)
        if "complete" not in states:
            raise RuntimeError("No usable MDA results. Inspect native logs.")
