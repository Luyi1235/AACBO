"""Fixed terminal predictive weights; run via run_weights.cmd on the workstation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import traceback

if __name__ == "__main__":
    from experiments.launch_v010 import bind
    bind("fixed weights")

import numpy as np
import psutil
import scipy
from aacbo import Graph, Optimizer
from examples.layer2_otter import fixed_terminal_pair
from experiments.layer2_selection import SOURCE, SUITES, config, setup, read, write, _score, _worker_init

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "fixed_weights"
WEIGHTS = (0., .1, .25, .4, .5, .6, .75, .9, 1.)
ANCHORS = {0.: "residual", .5: "fixed", 1.: "shared"}
REVISION = "terminal-fixed-weights-01"


def key(w):
    return f"{w:.2f}"


@lru_cache(None)
def models(suite, task):
    base = fixed_terminal_pair(setup(suite, task)[-1])
    spec = base.specs["terminal"]
    f = spec.effects
    result = {}
    for w in WEIGHTS:
        # Endpoint families contain only the active GP: no zero log-priors.
        keep = [i for i,p in enumerate((w,1-w)) if p>0]
        family = replace(f, names=tuple(f.names[i] for i in keep),
                         options=tuple(f.options[i] for i in keep),
                         prior=tuple((w,1-w)[i] for i in keep))
        node = replace(spec,effects=family)
        result[w] = Graph(base.space, {b:[node if n.name=="terminal" else n for n in path]
                                       for b,path in base.paths.items()},base.objective,base.constraints)
    return result


def execute(root,check):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.log").open("a",encoding="utf-8") as f:
        def log(text):
            line = f"{datetime.now().isoformat(timespec='seconds')} {text}"
            print(line,flush=True)
            print(line,file=f,flush=True)
        try:
            log(f"START check={check} CPUs={psutil.Process().cpu_affinity()} workers=2 threads=1")
            plan = manifest()
            path = root/"manifest.json"
            if path.exists():
                if read(path)!=plan:
                    raise ValueError("Inputs, code or environment changed; keep runs separate.")
            elif (root/"blocks").exists():
                raise ValueError("Missing manifest for existing checkpoints")
            else:
                write(path,plan)
            jobs = [(root,suite,t,s) for suite,(ts,ss) in SUITES.items()
                    for t in (ts[-1:] if check else ts) for s in (ss[:1] if check else ss)]
            cached = [job for job in jobs if path_for(*job).is_file()]
            pending = [job for job in jobs if not path_for(*job).is_file()]
            log(f"{len(jobs)} blocks | {len(cached)} cached | {len(pending)} pending | w={WEIGHTS}")
            with ProcessPoolExecutor(2,initializer=_worker_init) as pool:
                if cached:
                    if not all(pool.map(block,cached)):
                        raise ValueError("Missing checkpoint")
                    log(f"Validated {len(cached)} cached blocks.")
                start = monotonic()
                for j,_ in enumerate(pool.map(block,pending),1):
                    if j==1 or j%2==0 or j==len(pending):
                        eta = int((monotonic()-start)*(len(pending)-j)/j)
                        log(f"{j+len(cached)}/{len(jobs)} | {pending[j-1][1:]} | ETA {timedelta(seconds=eta)}")
                if check:
                    stamps = [path_for(*j).stat().st_mtime_ns for j in jobs]
                    if not all(pool.map(block,jobs)) or stamps!=[path_for(*j).stat().st_mtime_ns for j in jobs]:
                        raise ValueError("Resume rewrote checkpoints")
            summary = summarize(jobs)
            for suite in SUITES:
                if summary[suite]["all"]["0.50"]["vs_half"]["ci95"]!=[0.,0.]:
                    raise ValueError("Invalid paired comparison")
            write(root/"summary.json",summary)
            write(root/"DONE.json",dict(blocks=len(jobs),trajectories=len(jobs)*len(WEIGHTS)))
            log("CHECK PASSED (temporary only)" if check else f"DONE: all | {root}")
        except BaseException:
            log(traceback.format_exc())
            raise


@lru_cache(None)
def references(suite):
    rows = read(SOURCE/f"{suite}.json")
    tasks,seeds = SUITES[suite]
    if [(r["task"],r["seed"]) for r in rows]!=[(t,s) for t in tasks for s in seeds]:
        raise ValueError(f"Missing or reordered controls: {suite}")
    return {(r["task"],r["seed"]):r for r in rows}


def path_for(root,suite,task,seed):
    return root/"blocks"/suite/str(task)/f"{seed}.json"


def block(job):
    root,suite,task,seed = job
    path = path_for(*job)
    pts,bank,lookup,valid,*_ = setup(suite,task)
    cfg = config(suite,seed)
    ref = references(suite)[task,seed]
    best = min(valid.values())
    if ref["budget"]!=cfg.budget or ref["optimum"]!=best:
        raise ValueError(f"Reference mismatch: {path}")
    meta = dict(suite=suite,task=task,seed=seed,optimum=best,budget=cfg.budget,revision=REVISION)
    resumed = path.exists()
    runs = {}
    if resumed:
        row = read(path)
        runs = row.pop("runs")
        if row!=meta or set(runs)!=set(map(key,WEIGHTS)):
            raise ValueError(f"Checkpoint mismatch: {path}")
    for w,g in models(suite,task).items():
        if not resumed:
            opt = Optimizer(g,cfg,revision=REVISION)
            opt.run(lambda p,i:bank[lookup[g.space.key(p)]])
            ids = [lookup[g.space.key(r["design"])] for r in opt.history]
            for j,(i,r) in enumerate(zip(ids,opt.history)):
                if (r["detail"]["candidates"]!=len(pts)-j or
                        valid.get(i)!=(r["objective"] if r["feasible"] else None)):
                    raise ValueError("Enumeration or objective mismatch")
                if j>=cfg.initial:
                    weights = r["detail"]["structures"]["terminal"]
                    for name,target in (("shared",w),("residual",1-w)):
                        if abs(weights.get(name,{}).get("weight",0.)-target)>1e-12:
                            raise ValueError("Unexpected evidence update")
            runs[key(w)] = dict(ids=ids,**_score(ids,valid,best,cfg.budget))
        run = runs[key(w)]
        ids = run["ids"]
        if (len(ids)!=cfg.budget or len(set(ids))!=cfg.budget or
                any(type(i)!=int or not 0<=i<len(pts) for i in ids) or
                ids[:4]!=ref["runs"]["fixed"]["ids"][:4] or
                run!=dict(ids=ids,**_score(ids,valid,best,cfg.budget))):
            raise ValueError(f"Invalid trajectory: {path} {w}")
        if w in ANCHORS:
            previous = ref["runs"][ANCHORS[w]]["ids"]
            if ids[:len(previous)]!=previous:
                raise ValueError(f"Control replication failed: {path} {w}")
    if not resumed:
        write(path,dict(**meta,runs=runs))
    return resumed


def manifest():
    files = [*sorted((ROOT/"aacbo").glob("*.py")),Path(__file__)]
    files += [ROOT/"experiments"/f"{n}.py" for n in (
        "layer2_selection","residual_only","mechanism_v017","mechanism_v018",
        "validate_mechanism_v017","validate_mechanism_v018","validate_mechanism_v013",
        "validate_trend_pair_v012","route_transfer_v015","validate_v011","pilot_v010","launch_v010")]
    files += [ROOT/"examples"/f"{n}.py" for n in ("layer2_otter","otter","trend_otter","residual_otter")]
    files += [SOURCE/f"{suite}.json" for suite in SUITES]
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    inputs = {}
    for suite,(tasks,seeds) in SUITES.items():
        references(suite)
        for task in tasks:
            pts,bank,_,valid,*_ = setup(suite,task)
            inputs[f"{suite}/{task}"] = hashlib.sha256(
                json.dumps([pts,bank,valid],sort_keys=True,allow_nan=False).encode()).hexdigest()
    return dict(revision=REVISION,weights=list(WEIGHTS),inputs=inputs,hashes=hashes,
                suites={s:[list(ts),list(ss)] for s,(ts,ss) in SUITES.items()},
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__)


def summarize(jobs):
    result = {}
    for suite,(tasks,seeds) in SUITES.items():
        rows = [read(path_for(*job)) for job in jobs if job[1]==suite]
        if not rows:
            continue
        groups = {"all":rows}
        groups.update({str(t):[r for r in rows if r["task"]==t] for t in tasks})
        if suite!="air":
            groups["heterogeneous"] = [r for r in rows if not r["task"].startswith("shared_")]
        result[suite] = {}
        for name,group in groups.items():
            if not group:
                continue
            seed_ids = sorted({r["seed"] for r in group})
            if [r["seed"] for r in group]!=seed_ids*(len(group)//len(seed_ids)):
                raise ValueError("Unpaired results")
            draws = np.random.default_rng(20261214).integers(len(seed_ids),size=(10000,len(seed_ids)))
            def arr(w,metric):
                return np.array([r["runs"][key(w)][metric] for r in group],float)
            def contrast(delta):
                seed_mean = delta.reshape(-1,len(seed_ids)).mean(axis=0)
                return dict(mean=float(delta.mean()),
                            ci95=np.percentile(seed_mean[draws].mean(axis=1),[2.5,97.5]).tolist())
            stats = result[suite][name] = {}
            budget = group[0]["budget"]
            for w in WEIGHTS:
                hit = arr(w,"within005")
                regret = arr(w,"final_regret")
                diff = hit-arr(.5,"within005")
                stats[key(w)] = dict(n=len(group),first=float(hit.mean()),hits=int(sum(hit<=budget)),
                    hit6=int(sum(hit<=6)),exact=int(sum(arr(w,"exact")<=budget)),
                    regret=float(regret.mean()),vs_half=contrast(diff),
                    regret_vs_half=contrast(regret-arr(.5,"final_regret")),
                    extra_misses=int(sum((hit>budget)&(arr(.5,"within005")<=budget))),
                    slower=int(sum(diff>0)),faster=int(sum(diff<0)))
    return result


if __name__=="__main__":
    import msvcrt
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("check","all"))
    args = parser.parse_args()
    with (ROOT/"results/.fixed_weights.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise SystemExit("A fixed weight run is already active.")
        if args.stage=="check":
            with TemporaryDirectory() as tmp:
                execute(Path(tmp),True)
        else:
            execute(OUT,False)
