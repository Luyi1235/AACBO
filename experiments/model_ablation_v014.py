"""v0.14 exploratory model ablation on frozen v0.13 synthetic tasks.

No change to AACBO core, acquisition, physical truth, or old results.
New controls separate domain-scaled coefficient priors from partial sharing.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from aacbo import Config, EffectFamily, Graph, Optimizer
from aacbo.search import select
from experiments import mechanism_v013 as old
from experiments.validate_mechanism_v013 import (
    ROOT, OUT as ARCHIVE, _score, _validate_runs, _worker_init, read, write,
)

OUT = ROOT / "results" / "validation_v014" / "model_ablation"
REVISION = "v014-domain-prior-partial-sharing"
NEW = ("scaled_shared", "scaled_private", "scaled_pair", "scaled_binary",
       "hierarchy_raw", "hierarchy_scaled")
MODES = old.MODES + NEW
STEPS = (4, 6, 8)
LAMBDAS = (0., .25, 1.)


@lru_cache(None)
def prior_spec():
    spec = old.graphs()["shared_cv"].specs["terminal"]
    raw = spec.effects.options[0].sd
    # Only known design coordinates, never observed response/optimum.
    features = np.array([[old.physical_features(p)[k] for k in spec.parents]
                         for p in old.grid()])
    spans = np.ptp(features, axis=0)
    # Retain original prior where it is already broad. A variable coefficient
    # should allow at least one residual SD of output variation across its domain.
    scaled = (raw[0],) + tuple(float(max(s, spec.sd / w)) if w > 0 else s
                               for s, w in zip(raw[1:], spans))
    return dict(parents=list(spec.parents), spans=spans.tolist(),
                raw=list(raw), scaled=list(scaled), residual_sd=spec.sd)


@lru_cache(None)
def graphs():
    original = old.graphs()
    base = original["shared_cv"]
    spec = base.specs["terminal"]
    common = spec.effects.options[0]
    result = dict(original)
    for name in NEW:
        sd = tuple(prior_spec()["scaled" if name.startswith("scaled") or
                                name.endswith("_scaled") else "raw"])
        shared = replace(common, sd=sd)
        def alternative(lam):
            return replace(shared, share=(1.-lam,)*len(sd), residual_share=0.)
        residual, private = alternative(0.), alternative(1.)
        if name == "scaled_shared":
            names, options, prior = ("shared",), (shared,), (1.,)
        elif name == "scaled_private":
            names, options, prior = ("private",), (private,), (1.,)
        elif name == "scaled_pair":
            names, options, prior = ("shared", "residual"), (shared,residual), (.5,.5)
        elif name == "scaled_binary":
            names, options, prior = ("shared", "private"), (shared,private), (.5,.5)
        else:
            names = ("shared", "vary_0", "vary_025", "vary_1")
            options = (shared,) + tuple(alternative(l) for l in LAMBDAS)
            prior = (.5, 1/6, 1/6, 1/6)
        terminal = replace(spec, effects=EffectFamily(names, options, prior))
        result[name] = Graph(base.space,
                             {b:[terminal if n.name=="terminal" else n for n in path]
                              for b,path in base.paths.items()},
                             base.objective, base.constraints)
    return result


def config(seed):
    return Config(seed=int(seed), initial=old.INITIAL, budget=old.BUDGET,
                  draws=old.DRAWS, pool=32, refine=0, strata_limit=84)


def replay(task, seed, mode):
    graph0, points, bank, lookup, obs, valid = old.data(task)
    graph = graphs()[mode]
    opt = Optimizer(graph, config(seed), revision=REVISION)
    opt.run(lambda p,i: bank[lookup[graph0.space.key(p)]])
    ids = [lookup[graph0.space.key(r["design"])] for r in opt.history]
    for j,(i,r) in enumerate(zip(ids,opt.history)):
        if (r["detail"]["candidates"] != len(points)-j or
                r["objective"] != obs[i][graph.objective] or
                r["feasible"] != (i in valid)):
            raise ValueError((task,seed,mode,j,"enumeration or response"))
    return dict(ids=ids, **_score(ids,valid,min(valid.values()),old.BUDGET),
                selection_s=float(sum(r["selection_s"] for r in opt.history)),
                terminal_weights=[r["detail"]["structures"]["terminal"]
                                  for r in opt.history[old.INITIAL:]])


def fixed_history(task, seed, ids, mode):
    """Diagnostic only: true outcomes are scored AFTER the candidate is selected."""
    g0, points, bank, lookup, obs, valid = old.data(task)
    graph = graphs()[mode]
    history = [dict(design=points[i], values=bank[i]["values"], status="complete",
                    objective=obs[i][graph.objective], feasible=i in valid) for i in ids]
    incumbent = min((valid[i] for i in ids if i in valid), default=None)
    best = min(valid.values())
    point, detail = select(graph, history, incumbent, config(seed))
    chosen = lookup[g0.space.key(point)]
    remaining = [i for i in range(len(points)) if i not in ids]
    if chosen not in remaining or detail["candidates"] != len(remaining):
        raise ValueError("Invalid diagnostic selection")
    model = graph.fit(history,old.DRAWS,seed).models["terminal"]
    error = {}
    for branch in graph.space.branches:
        group = [i for i in remaining if points[i]["branch"] == branch]
        if group:
            x = np.array([[obs[i][k] for k in model.spec.parents] for i in group])
            mu, _ = model.predict(x,branch)
            error.update({i:abs(float(m)-obs[i]["terminal"]) for i,m in zip(group,mu)})
    near = [i for i in remaining if i in valid and valid[i] <= best*1.005+1e-9]
    pairs = [(i,i+len(points)//2) for i in range(len(points)//2)
             if i in remaining and i+len(points)//2 in remaining]
    contrast = []
    for a,b in pairs:
        x,y = [np.array([[obs[i][k] for k in model.spec.parents]]) for i in (a,b)]
        ma = model.predict(x,points[a]["branch"])[0][0]
        mb = model.predict(y,points[b]["branch"])[0][0]
        contrast.append(abs(float(mb-ma)-(obs[b]["terminal"]-obs[a]["terminal"])))
    return dict(chosen=chosen, feasible=chosen in valid, hit_next=chosen in near,
                actual_improvement=(max(0.,incumbent-valid[chosen])
                                    if incumbent is not None and chosen in valid else
                                    0. if incumbent is not None else None),
                acquisition=detail["score"],
                mae=float(np.mean(list(error.values()))),
                near_mae=float(np.mean([error[i] for i in near])) if near else None,
                contrast_mae=float(np.mean(contrast)) if contrast else None,
                weights=model.structure)


def load_baseline(task,seed):
    row = read(ARCHIVE/task/f"{seed}.json")
    _,points,_,_,_,valid = old.data(task)
    if (row["task"]!=task or row["seed"]!=seed or row["budget"]!=old.BUDGET or
            row["initial"]!=old.INITIAL or row["draws"]!=old.DRAWS or
            row["optimum"]!=min(valid.values()) or row["grid_size"]!=len(points)):
        raise ValueError((task,seed,"v013 baseline metadata"))
    _validate_runs(row["runs"],len(points),valid,min(valid.values()))
    return row


def validate(row,task,seed,baseline):
    _,points,_,_,_,valid = old.data(task)
    if (row["task"],row["seed"],row["optimum"]) != (task,seed,min(valid.values())):
        raise ValueError("v014 metadata")
    if set(row["runs"]) != set(NEW) or row["replicated_ids"] != baseline["runs"]["trend_pair"]["ids"]:
        raise ValueError("v014 methods or replication")
    start = baseline["runs"]["trend_pair"]["ids"][:old.INITIAL]
    for mode,r in row["runs"].items():
        ids = r["ids"]
        if (len(ids)!=old.BUDGET or len(set(ids))!=len(ids) or ids[:old.INITIAL]!=start
                or any(type(i) is not int or not 0<=i<len(points) for i in ids)):
            raise ValueError((task,seed,mode,"ids"))
        if any(r.get(k)!=v for k,v in _score(ids,valid,min(valid.values()),old.BUDGET).items()):
            raise ValueError((task,seed,mode,"score"))
        if not math.isfinite(r["selection_s"]) or r["selection_s"]<0:
            raise ValueError("selection time")
        if len(r["terminal_weights"])!=old.BUDGET-old.INITIAL:
            raise ValueError("weight history")
        names = set(graphs()[mode].specs["terminal"].effects.names)
        for step in r["terminal_weights"]:
            if set(step)!=names or not all(math.isfinite(w["log_evidence"]) and
                    math.isfinite(w["weight"]) and 0<=w["weight"]<=1 for w in step.values()):
                raise ValueError("weight values")
            if not math.isclose(sum(w["weight"] for w in step.values()),1.,abs_tol=1e-12):
                raise ValueError("weight normalization")
    reference = baseline["runs"]["trend_pair"]["ids"]
    expected = [n for n in STEPS if _score(reference[:n],valid,min(valid.values()),n)["within005"]>n]
    if set(row["diagnostics"]) != set(map(str,expected)):
        raise ValueError("diagnostic prefixes")
    for n in expected:
        d = row["diagnostics"][str(n)]
        if d["history"] != reference[:n] or set(d["modes"])!=set(MODES):
            raise ValueError("diagnostic history")
        for mode,item in d["modes"].items():
            i=item["chosen"]
            if i in reference[:n] or not 0<=i<len(points):
                raise ValueError("diagnostic candidate")
            if item["hit_next"] != (i in valid and valid[i]<=min(valid.values())*1.005+1e-9):
                raise ValueError("diagnostic true hit")
    return row


def block(job):
    root,task,seed = job
    baseline = load_baseline(task,seed)
    path = root/task/f"{seed}.json"
    if path.exists():
        validate(read(path),task,seed,baseline)
        return task,seed
    reference = baseline["runs"]["trend_pair"]["ids"]
    replicated = replay(task,seed,"trend_pair")
    if replicated["ids"]!=reference:
        raise ValueError((task,seed,"v013 trend_pair reproduction mismatch"))
    valid = old.data(task)[5]
    diagnostics={}
    for n in STEPS:
        if _score(reference[:n],valid,min(valid.values()),n)["within005"]<=n:
            continue
        diagnostics[str(n)] = dict(history=reference[:n],
              modes={m:fixed_history(task,seed,reference[:n],m) for m in MODES})
        if diagnostics[str(n)]["modes"]["trend_pair"]["chosen"]!=reference[n]:
            raise ValueError("Fixed-history replay differs from archived decision")
    row=dict(task=task,seed=seed,optimum=min(valid.values()),replicated_ids=replicated["ids"],
             runs={m:replay(task,seed,m) for m in NEW},diagnostics=diagnostics)
    validate(row,task,seed,baseline)
    write(path,row)
    return task,seed


def manifest():
    files = [*sorted((ROOT/"aacbo").glob("*.py")),
             *[ROOT/"examples"/n for n in ("otter.py","trend_otter.py","residual_otter.py")],
             *[ROOT/"experiments"/n for n in ("mechanism_v013.py","validate_mechanism_v013.py",
                                              "pilot_v010.py","launch_v010.py")],
             Path(__file__)]
    source = [ARCHIVE/t/f"{s}.json" for t in old.TASKS for s in old.SEEDS]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(revision=REVISION, python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                tasks=list(old.TASKS),seeds=list(old.SEEDS),modes=list(MODES),new=list(NEW),
                budget=old.BUDGET,initial=old.INITIAL,draws=old.DRAWS,
                prior=prior_spec(), lambdas=list(LAMBDAS),diagnostic_steps=list(STEPS),
                hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files+source})


def summarize(root,tasks=old.TASKS,seeds=old.SEEDS):
    rows = {}
    for t in tasks:
        for s in seeds:
            baseline=load_baseline(t,s)
            row=validate(read(root/t/f"{s}.json"),t,s,baseline)
            rows[t,s]=dict(runs={**baseline["runs"],**row["runs"]},diagnostics=row["diagnostics"])
    def arr(mode,key,labels):
        return np.array([[rows[t,s]["runs"][mode][key] for s in seeds] for t in labels],float)
    boot=np.random.default_rng(4140).integers(len(seeds),size=(10000,len(seeds)))
    def paired(m,b,key,labels):
        a,c=arr(m,key,labels),arr(b,key,labels)
        if not np.isfinite(a).all() or not np.isfinite(c).all():
            return None
        d=a-c
        return dict(mean=float(d.mean()),ci95=np.percentile(d.mean(axis=0)[boot].mean(axis=1),
                                                           [2.5,97.5]).tolist(),
                    worse=float((d>1e-9).mean()))
    def stats(m,labels):
        a=arr(m,"within005",labels)
        r=arr(m,"final_regret",labels)
        finite=np.isfinite(r)
        return dict(first005=float(a.mean()),hit6=int((a<=6).sum()),hit12=int((a<=old.BUDGET).sum()),
                    exact_hits=int((arr(m,"exact",labels)<=old.BUDGET).sum()),
                    final_regret=float(r[finite].mean()) if finite.any() else None,
                    no_feasible=int((~finite).sum()),
                    selection_s=float(arr(m,"selection_s",labels).mean()))
    groups={"all":tuple(tasks),"heterogeneous":tuple(t for t in tasks if t!="shared_control")}
    comparisons={}
    for group,labels in groups.items():
        if not labels: continue
        comparisons[group]={m:dict(**stats(m,labels),
                contrasts={b:{k:paired(m,b,k,labels) for k in ("within005","final_regret")}
                           for b in ("shared_cv","private_cv","trend_pair","binary",
                                     "scaled_shared","scaled_private","scaled_pair","scaled_binary",
                                     "hierarchy_raw") if b!=m}) for m in MODES}
    diagnostic={}
    for t in tasks:
        diagnostic[t]={}
        for n in STEPS:
            items=[rows[t,s]["diagnostics"][str(n)]["modes"] for s in seeds
                   if str(n) in rows[t,s]["diagnostics"]]
            def average(m,k):
                vals=[x[m][k] for x in items if x[m][k] is not None]
                return float(np.mean(vals)) if vals else None
            diagnostic[t][str(n)]=dict(n=len(items),modes={m:{
                k:average(m,k) for k in ("hit_next","actual_improvement","mae","near_mae","contrast_mae")}
                for m in MODES})
    return dict(blocks=len(rows),new_trajectories=len(rows)*len(NEW),
                baseline_trajectories=len(rows)*len(old.MODES),replications=len(rows),
                prior=prior_spec(),groups=comparisons,
                per_task={t:{m:stats(m,(t,)) for m in MODES} for t in tasks},
                fixed_history=diagnostic,
                caveat="Exploratory reuse of v013 tasks; seed intervals are not new-task evidence.")


def execute(root,check=False):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    p=root/"manifest.json"
    expected=manifest()
    if p.exists():
        if read(p)!=expected: raise ValueError("Manifest changed; use a fresh output directory")
    else:
        if any(root.glob("*/*.json")): raise ValueError("Checkpoints without manifest")
        write(p,expected)
    pairs=[("climb_power",3100),("induced_drag",3110)] if check else [
        (t,s) for t in old.TASKS for s in old.SEEDS]
    jobs=[(root,t,s) for t,s in pairs]
    with ProcessPoolExecutor(2,initializer=_worker_init) as pool:
        first=[]
        for j,v in enumerate(pool.map(block,jobs),1):
            first.append(v)
            if j%8==0 or j==len(jobs): print(f"v014 {j}/{len(jobs)} blocks",flush=True)
        if check:
            stamps={root/t/f"{s}.json":(root/t/f"{s}.json").stat().st_mtime_ns for t,s in pairs}
            if list(pool.map(block,jobs))!=first or any(p.stat().st_mtime_ns!=v for p,v in stamps.items()):
                raise ValueError("Resume changed checkpoints")
            print("CHECK PASSED",flush=True)
            return
    if set(root.glob("*/*.json"))!={root/t/f"{s}.json" for t,s in pairs}:
        raise ValueError("Unexpected checkpoint set")
    result=summarize(root)
    write(root/"summary.json",result)
    for m,r in result["groups"]["all"].items():
        print(m,r["first005"],r["hit12"],r["final_regret"],flush=True)
    print("DONE",result["blocks"],"blocks",result["new_trajectories"],"new trajectories",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("check","all"),nargs="?",default="check")
    args=parser.parse_args()
    if os.name!="nt": raise SystemExit("Use Windows workstation; CI runs portable tests.")
    from experiments.launch_v010 import bind
    import msvcrt
    bind("v0.14 model ablation")
    lock=ROOT/"results"/".v014-model.lock"
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open("a+b") as f:
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise SystemExit("Another v014 run is active.")
        if args.stage=="check":
            with TemporaryDirectory() as tmp: execute(Path(tmp)/"check",True)
        else: execute(OUT)


if __name__=="__main__":
    main()
