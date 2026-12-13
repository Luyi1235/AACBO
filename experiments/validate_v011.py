"""Paired v0.11 development experiments. Never invokes the flight solver."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import hashlib
from itertools import product
import json
import msvcrt
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from experiments.launch_v010 import ROOT, bind

if __name__ == "__main__":
    bind("v0.11")

import numpy as np
import scipy
from aacbo import Config, Graph, Optimizer
from examples.otter import problem
from examples.residual_otter import residual_graph
from examples.trend_otter import trend_graph
from experiments.pilot_v010 import MATCHED, CLIMB, KM, limit, read, write
from experiments.residual import archive, calibration, OUT as PREVIOUS, MISSIONS
from experiments.residual_fit import fit

OUT = ROOT/"results/validation_v011"
ROUTES = tuple(sorted((*MISSIONS, *KM)))
SEEDS = range(3100, 3124)
SPEED = (57., 59., 61., 63., 65., 67., 69.)
TASKS = {"same": ("same", 0, 0)}
for kind in ("offset", "slope", "curve", "local"):
    for center in ((59, 63, 67) if kind == "local" else (0,)):
        for amplitude in (-5, -2, -.5, .5, 2, 5):
            TASKS[f"{kind}_{center}_{amplitude}"] = (kind, amplitude, center)

STAGES = {
    1: ((*KM, "same", "offset_0_-2", "slope_0_2", "curve_0_-2", "local_63_-2"),
        ("guard", "binary", "no_offset", "no_residual", "no_private", "fixed", "balanced")),
    2: (tuple(TASKS), ("guard", "private", "shared", "grouped", "fixed", "v010")),
    3: (ROUTES, ("guard_cv", "guard_raw", "v010", "original_cv", "shared_cv", "private_cv")),
}


def synthetic(task, p):
    kind, a, center = TASKS[task]
    v = p["speed"]
    s, u = v/63., (v-63.)/6.
    lfp = p["branch"] == "lfp"
    mass = 4127.804798157522 + 120*1.42*p["parallel"]*(.030 if lfp else .048)
    t = 36*s**2 + 39*(mass/5350/s)**2 + 300*(s-1)**2 + .2*(p["climb"]-2.5)
    if lfp:
        t += a*dict(same=0., offset=1., slope=u, curve=u*u,
                    local=np.exp(-((v-center)/1.5)**2))[kind]
    return dict(values=dict(terminal=float(t), gap=float(.65*(t/75.)**2*s),
                            soc_delta=0., throttle_excess=-.3+.2*(s-1)))


@lru_cache(None)
def data(label):
    if label in ROUTES:
        return archive(label)[:6]
    base = problem("private", grid=True, domain=(MATCHED.items(), SPEED, CLIMB))
    g = trend_graph(base, 100, basis="free")
    pts = [dict(branch=b, parallel=p, speed=v, climb=h) for b, levels in MATCHED.items()
           for p,v,h in product(levels, SPEED, CLIMB)]
    bank = [synthetic(label,p) for p in pts]
    lookup = {g.space.key(p):i for i,p in enumerate(pts)}
    obs = {i:g.observed(p,bank[i]["values"]) for i,p in enumerate(pts)}
    valid = {i:o["energy"] for i,o in obs.items() if all(o[k]<=0 for k in g.constraints)}
    return g,pts,bank,lookup,obs,valid


@lru_cache(None)
def graph_for(label, mode, fraction):
    g = data(label)[0]
    if mode == "v010":
        return g
    scale = "original" if mode == "guard_raw" else fraction
    full = residual_graph(g, structure="fallback", scale=scale)
    spec = full.specs["terminal"]
    name = mode.removesuffix("_cv")
    if name in ("shared", "private", "grouped"):
        # Rebuild from the original design domain, not an already expanded DAG.
        d = g.space.branches
        first = next(iter(d.values()))
        base = problem("private",grid=True,domain=(
            [(b,x["parallel"]) for b,x in d.items()],first["speed"],first["climb"]))
        full = trend_graph(base, label if label in ROUTES else 100, name, basis="free")
        family = full.specs["terminal"].effects
    else:
        f = spec.effects
        keep = {"binary": (0,3), "no_offset": (0,2,3), "no_residual": (0,1,3),
                "original": (0,1,3), "no_private": (0,1,2)}.get(name, (0,1,2,3))
        prior = (1/3,1/6,1/6,1/3) if name=="balanced" else (1/len(keep),)*len(keep)
        family = replace(f,names=tuple(f.names[i] for i in keep),
                         options=tuple(f.options[i] for i in keep),prior=prior,update=name!="fixed")
    terminal = replace(spec,effects=family)
    return Graph(full.space,{b:[terminal if n.name=="terminal" else n for n in path]
                             for b,path in full.paths.items()},full.objective,full.constraints)


def block(job):
    folder,stage,label,seed,fraction = job
    path = folder/str(label)/f"{seed}.json"
    g,pts,bank,lookup,_,valid = data(label)
    modes = STAGES[stage][1]
    start = None
    best = min(valid.values())
    metadata = dict(stage=stage,label=label,seed=seed,fraction=fraction,optimum=best)
    cached = path.exists()
    runs = {}
    if cached:
        row = read(path)
        runs = row.pop("runs")
        if row!=metadata or set(runs)!=set(modes):
            raise ValueError(path)
    for mode in modes:
        if not cached:
            graph = graph_for(label,mode,fraction)
            opt = Optimizer(graph,Config(seed=seed,initial=4,budget=12,draws=128,refine=0,
                                         strata_limit=84),
                            revision="validation-v011")
            opt.run(lambda p,i:bank[lookup[g.space.key(p)]])
            ids = [lookup[g.space.key(r["design"])] for r in opt.history]
            if any(r["detail"]["candidates"]!=len(pts)-j or
                   valid.get(i)!=(r["objective"] if r["feasible"] else None)
                   for j,(i,r) in enumerate(zip(ids,opt.history))):
                raise ValueError("Candidate enumeration or objective mismatch")
            runs[mode] = dict(ids=ids,weights=[
                {k:v["weight"] for k,v in r["detail"]["structures"]["terminal"].items()}
                for r in opt.history[4:]])
        run = runs[mode]
        ids = run["ids"]
        start = start or ids[:4]
        if (ids[:4]!=start or len(ids)!=12 or len(set(ids))!=12 or len(run["weights"])!=8
                or not set(ids)<=set(range(len(pts)))):
            raise ValueError(path)
        def hit(ratio):
            return next((j for j,i in enumerate(ids,1)
                         if valid.get(i,np.inf)<=best*ratio+1e-9),13)
        scores = dict(values=[valid.get(i) for i in ids],within=hit(1.005),exact=hit(1.))
        if not cached:
            run.update(scores)
        if any(run[k]!=v for k,v in scores.items()):
            raise ValueError(path)
    # Same history for every predictive score, independent of candidate decisions.
    ref = runs["v010"]["ids"] if stage==3 else runs[modes[0]]["ids"]
    if label in TASKS:
        half = len(pts)//2
        ref = [int(i+j) for i in np.random.default_rng(seed).permutation(half)[:6]
               for j in (0,half)]
    for mode,run in runs.items():
        if not cached:
            run["calibration"] = calibration(graph_for(label,mode,fraction),pts,bank,ref,seed)
        if len(run["calibration"])!=8:
            raise ValueError(path)
    if not cached:
        write(path,dict(**metadata,runs=runs))
    return {k:r["within"] for k,r in runs.items()}


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def plan():
    if ROUTES!=(97,98,100,101,106,109,110,112):
        raise ValueError("Unexpected archive")
    inputs = {}
    for label in (*ROUTES,*TASKS):
        _,pts,bank,lookup,obs,valid = data(label)
        if not valid or len(pts)!=len(lookup) or len(obs)!=len(pts):
            raise ValueError(label)
        histories = [r["ids"] for r in archive(label)[6]] if label in ROUTES else []
        inputs[str(label)] = digest([pts,bank,histories])
    folds = {str(k):fit(t for t in ROUTES if t!=k) for k in ROUTES}
    historical = read(PREVIOUS/"fit.json")
    if historical["labels"]!=[97,109] or not np.isclose(fit()["fraction"],historical["fraction"]):
        raise ValueError("Historical scale mismatch")
    files = [*sorted((ROOT/"aacbo").glob("*.py")),Path(__file__)]
    files += [ROOT/"experiments"/f"{n}.py" for n in
              ("launch_v010","residual","residual_fit","pilot_v010","early","trend")]
    files += [ROOT/"examples"/f"{n}.py" for n in ("otter","trend_otter","residual_otter")]
    return dict(inputs=inputs,folds=folds,historical=historical,python=sys.version,
                numpy=np.__version__,scipy=scipy.__version__,stages=STAGES,seeds=list(SEEDS),
                hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def execute(root, config, stages, check):
    manifest = root/"manifest.json"
    config = json.loads(json.dumps(config))
    if manifest.exists() and read(manifest)!=config:
        raise ValueError("Plan, environment or input changed. Do not mix results.")
    write(manifest,config)
    with ProcessPoolExecutor(2,initializer=limit) as pool:
        for stage in stages:
            labels,modes = STAGES[stage]
            folder = root/f"stage{stage}"
            pairs = ([(labels[0],3100),(labels[-1],3101)] if check else
                     list(product(labels,SEEDS)))
            jobs = [(folder,stage,k,s,(config["folds"][str(k)] if stage==3 else
                                      config["historical"])["fraction"]) for k,s in pairs]
            hits = {str(k):0 for k,s in pairs}
            for j,result in enumerate(pool.map(block,jobs),1):
                hits[str(pairs[j-1][0])] += int(result[modes[0]]<=4)
                if j%8==0 or j==len(jobs):
                    print(f"Stage {stage}: {j}/{len(jobs)} paired blocks",flush=True)
            if check and list(pool.map(block,jobs))!=[block(job) for job in jobs]:
                raise ValueError("Resume mismatch")
            write(folder/"DONE.json",dict(blocks=len(jobs),trajectories=len(jobs)*len(modes),
                                         initial_hits=hits))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("check","all","1","2","3"),nargs="?",default="all")
    stage = parser.parse_args().stage
    with (ROOT/"results/.v011.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise SystemExit("Another v0.11 validation is running.")
        limit()
        config = plan()
        if stage=="check":
            with TemporaryDirectory() as tmp:
                execute(Path(tmp),config,STAGES,True)
            print("CHECK PASSED. Temporary runs only.")
        else:
            execute(OUT,config,STAGES if stage=="all" else [int(stage)],False)
            print("DONE:",stage,"|",OUT)


if __name__=="__main__":
    main()
