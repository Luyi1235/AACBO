"""Paired, resumable v0.17 validation on the frozen new synthetic suite."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import scipy
from aacbo import Config, Optimizer
from experiments import mechanism_v017 as m
from experiments.validate_mechanism_v013 import ROOT, _score, _worker_init, read, write

OUT=ROOT/"results"/"validation_v017"/"mechanisms"
BOOT=10000


def config(seed,budget=m.BUDGET,draws=m.DRAWS):
    return Config(seed=int(seed),initial=m.INITIAL,budget=budget,draws=draws,
                  refine=0,strata_limit=128,candidates=512)


def replay(task,seed,mode,budget=m.BUDGET,draws=m.DRAWS):
    base,pts,bank,lookup,obs,valid=m.data(task)
    graph=m.graphs()[mode]
    opt=Optimizer(graph,config(seed,budget,draws),revision=m.REVISION)
    opt.run(lambda p,i:m.observation(mode,bank,obs,lookup[base.space.key(p)]))
    ids=[lookup[base.space.key(r["design"])] for r in opt.history]
    for j,(i,row) in enumerate(zip(ids,opt.history)):
        if (row["detail"]["candidates"]!=len(pts)-j
                or row["objective"]!=obs[i][base.objective]
                or row["feasible"]!=(i in valid)):
            raise ValueError((task,seed,mode,j,"candidate/response mismatch"))
    return dict(ids=ids,**_score(ids,valid,min(valid.values()),budget),
                selection_s=float(sum(r["selection_s"] for r in opt.history)),
                terminal_weights=[r["detail"].get("structures",{}).get("terminal",{})
                                  for r in opt.history[m.INITIAL:]])


def validate(row,task,seed,budget=m.BUDGET,draws=m.DRAWS):
    _,pts,_,_,_,valid=m.data(task)
    expected=dict(task=task,seed=seed,revision=m.REVISION,budget=budget,
                  draws=draws,grid_size=len(pts),feasible_grid=len(valid),
                  optimum=min(valid.values()))
    if any(row.get(k)!=v for k,v in expected.items()) or set(row["runs"])!=set(m.MODES):
        raise ValueError("Checkpoint metadata/methods mismatch")
    start=row["runs"][m.MODES[0]]["ids"][:m.INITIAL]
    for mode,run in row["runs"].items():
        ids=run["ids"]
        if (len(ids)!=budget or len(set(ids))!=len(ids) or ids[:m.INITIAL]!=start
                or any(type(i) is not int or not 0<=i<len(pts) for i in ids)):
            raise ValueError("Unpaired or invalid trajectory")
        if any(run.get(k)!=v for k,v in _score(ids,valid,min(valid.values()),budget).items()):
            raise ValueError("Invalid score")
        if not math.isfinite(run["selection_s"]) or run["selection_s"]<0:
            raise ValueError("Invalid timing")
        steps=run["terminal_weights"]
        if len(steps)!=budget-m.INITIAL:
            raise ValueError("Incomplete posterior record")
        names=() if mode.startswith("blackbox") else m.graphs()[mode].specs["terminal"].effects.names
        for step in steps:
            if set(step)!=set(names):
                raise ValueError("Invalid hypothesis labels")
            if names and (not all(math.isfinite(x["weight"]) and 0<=x["weight"]<=1
                                  and math.isfinite(x["log_evidence"]) for x in step.values())
                          or not math.isclose(sum(x["weight"] for x in step.values()),1.,abs_tol=1e-12)):
                raise ValueError("Invalid posterior weights")
            if mode.endswith("_fixed") and any(abs(x["weight"]-.5)>1e-12 for x in step.values()):
                raise ValueError("Frozen mixture changed weight")
    return row


def block(job):
    root,task,seed=job
    path=root/task/f"{seed}.json"
    if path.exists():
        validate(read(path),task,seed)
        return task,seed
    _,pts,_,_,_,valid=m.data(task)
    row=dict(task=task,seed=seed,revision=m.REVISION,budget=m.BUDGET,
             draws=m.DRAWS,grid_size=len(pts),feasible_grid=len(valid),optimum=min(valid.values()),
             runs={mode:replay(task,seed,mode) for mode in m.MODES})
    validate(row,task,seed)
    write(path,row)
    return task,seed


def manifest():
    files=[*sorted((ROOT/"aacbo").glob("*.py")),
           *[ROOT/"examples"/n for n in ("otter.py","trend_otter.py","residual_otter.py")],
           *[ROOT/"experiments"/n for n in ("mechanism_v017.py","route_transfer_v015.py",
                     "validate_trend_pair_v012.py","validate_mechanism_v013.py","pilot_v010.py",
                     "launch_v010.py")],Path(__file__)]
    return json.loads(json.dumps(dict(revision=m.REVISION,python=sys.version,numpy=np.__version__,
        scipy=scipy.__version__,tasks=m.TASKS,definitions=m.DEFINITIONS,seeds=m.SEEDS,
        modes=m.MODES,grid=m.grid(),budget=m.BUDGET,initial=m.INITIAL,draws=m.DRAWS,
        fraction=m.FRACTION,bootstrap=BOOT,priors={
            mode:list(g.specs["terminal"].effects.options[0].sd)
            for mode,g in m.graphs().items() if "terminal" in g.specs},
        hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),
        allow_nan=False))


def summarize(root,tasks=m.TASKS,seeds=m.SEEDS):
    rows={(t,s):validate(read(root/t/f"{s}.json"),t,s)["runs"] for t in tasks for s in seeds}
    boot=np.random.default_rng(4170).integers(len(seeds),size=(BOOT,len(seeds)))
    def arr(mode,key,ts):
        return np.array([[rows[t,s][mode][key] for s in seeds] for t in ts],float)
    def stats(mode,ts):
        a=arr(mode,"within005",ts)
        r=arr(mode,"final_regret",ts)
        finite=np.isfinite(r)
        e=arr(mode,"exact",ts)
        feas=arr(mode,"first_feasible",ts)
        return dict(first005=float(a.mean()),hits={str(n):int((a<=n).sum()) for n in (4,6,8,12,16)},
                    exact_hits=int((e<=m.BUDGET).sum()),exact_first=float(e.mean()),
                    no_feasible=int((~finite).sum()),
                    regret_conditional=float(r[finite].mean()) if finite.any() else None,
                    first_feasible=float(feas.mean()),selection_s=float(arr(mode,"selection_s",ts).mean()))
    def diff(a,b,key,ts):
        d=arr(a,key,ts)-arr(b,key,ts)
        if not np.isfinite(d).all():
            return None # never pretend infeasible trajectories have zero regret
        return dict(mean=float(d.mean()),ci95=np.percentile(d.mean(axis=0)[boot].mean(axis=1),
                          [2.5,97.5]).tolist(),slower=float((d>1e-9).mean()))
    contrasts=[(p+"pair",p+c) for p in ("raw_","domain_") for c in ("shared","private","fixed")]
    contrasts += [("domain_pair","raw_pair"),("domain_shared","raw_shared"),
                  ("domain_private","raw_private")]
    contrasts += [(p,b) for p in ("raw_pair","domain_pair") for b in ("blackbox_mixed","blackbox_private")]
    groups={"all":tuple(tasks),"shared":tuple(t for t in tasks if t.startswith("shared")),
            "heterogeneous":tuple(t for t in tasks if not t.startswith("shared"))}
    results={}
    for label,ts in groups.items():
        if not ts: continue
        results[label]=dict(blocks=len(ts)*len(seeds),methods={n:stats(n,ts) for n in m.MODES},
            comparisons={a+" - "+b:{key:diff(a,b,key,ts) for key in ("within005","final_regret")}
                         for a,b in contrasts})
    weights={t:{mode:[float(np.mean([rows[t,s][mode]["terminal_weights"][i]["residual"]["weight"]
                        for s in seeds])) for i in range(m.BUDGET-m.INITIAL)]
                for mode in ("raw_pair","domain_pair")} for t in tasks}
    return dict(blocks=len(rows),trajectories=len(rows)*len(m.MODES),groups=results,
                per_task={t:{n:stats(n,(t,)) for n in m.MODES} for t in tasks},
                mean_residual_weight=weights,
                limits="Analytical synthetic tasks, fixed task definitions; bootstrap resamples seeds only.")


def execute(root,check=False):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    mp=root/"manifest.json";expected=manifest()
    if mp.exists():
        if read(mp)!=expected: raise ValueError("Manifest changed")
    else:
        if any(root.glob("*/*.json")): raise ValueError("Checkpoints without manifest")
        write(mp,expected)
    pairs=[(m.TASKS[0],m.SEEDS[0]),(m.TASKS[-1],m.SEEDS[1])] if check else [
        (t,s) for t in m.TASKS for s in m.SEEDS]
    jobs=[(root,t,s) for t,s in pairs]
    with ProcessPoolExecutor(2,initializer=_worker_init) as pool:
        done=[]
        for i,item in enumerate(pool.map(block,jobs),1):
            done.append(item)
            if i%8==0 or i==len(jobs): print(f"v017 {i}/{len(jobs)} blocks",flush=True)
        if check:
            stamps={root/t/f"{s}.json":(root/t/f"{s}.json").stat().st_mtime_ns for t,s in pairs}
            if list(pool.map(block,jobs))!=done or any(p.stat().st_mtime_ns!=v for p,v in stamps.items()):
                raise ValueError("Resume changed checkpoints")
            print("CHECK PASSED",flush=True)
            return
    if set(root.glob("*/*.json"))!={root/t/f"{s}.json" for t,s in pairs}:
        raise ValueError("Unexpected checkpoint set")
    summary=summarize(root)
    write(root/"summary.json",summary)
    for name,stats in summary["groups"]["all"]["methods"].items():
        print(name,stats["first005"],stats["hits"]["16"],stats["regret_conditional"],flush=True)
    print("DONE",summary["blocks"],"blocks",summary["trajectories"],"trajectories",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("check","all"),nargs="?",default="check")
    a=p.parse_args()
    if os.name=="nt":
        from experiments.launch_v010 import bind
        import msvcrt
        bind("v0.17 new mechanism stress test")
        lock=ROOT/"results"/".v017-mechanisms.lock"
        lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open("a+b") as f:
            try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError: raise SystemExit("Another v0.17 run is active.")
            if a.stage=="check":
                with TemporaryDirectory() as tmp: execute(Path(tmp)/"check",True)
            else: execute(OUT)
    elif a.stage=="check":
        with TemporaryDirectory() as tmp: execute(Path(tmp)/"check",True)
    else:
        raise SystemExit("Full run is reserved for the workstation.")


if __name__=="__main__":
    main()
