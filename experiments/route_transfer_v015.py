"""v0.15: transfer the frozen v0.14 scale rule to eight existing aircraft routes.

Only development archives are read; no RCAIDE calls or formal holdout access.
The v0.12 raw trend_pair is reproduced before accepting each paired block.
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
from aacbo import Config, Graph, Known, Optimizer
from experiments import validate_trend_pair_v012 as old
from experiments.validate_mechanism_v013 import _score, read, write, _worker_init

ROOT = old.ROOT
ARCHIVE = old.OUT
OUT = ROOT / "results" / "validation_v015" / "routes"
ROUTES = (97, 98, 100, 101, 106, 109, 110, 112)
SEEDS = tuple(range(3100, 3124))
NEW = ("scaled_pair", "scaled_terminal_shared", "scaled_terminal_private",
       "scaled_full_shared", "scaled_full_private")
MODES = old.MODES + NEW
REVISION = "v015-frozen-scale-route-transfer"


def scale_rule(graph, points):
    """Compute terminal-parent ranges from the known DAG and designs alone.

    Never evaluate a Learned node or use its observed value to set the prior.
    Raise rather than silently substituting an unknown feature.
    """
    spec = graph.specs["terminal"]
    raw = spec.effects.options[0].sd
    inputs = []
    for point in points:
        values = graph.space.canonical(point)
        nodes = {n.name:n for n in graph.paths[point["branch"]]}
        def known(key):
            if key not in values:
                node = nodes[key]
                if not isinstance(node, Known):
                    raise ValueError("Scale rule requires known design feature: "+key)
                values[key] = float(node.fn(*(known(k) for k in node.parents)))
            return values[key]
        inputs.append([known(k) for k in spec.parents])
    x = np.asarray(inputs)
    if not np.isfinite(x).all() or not len(x):
        raise ValueError("Invalid domain features")
    spans = np.ptp(x, axis=0)
    sd = (raw[0],) + tuple(float(max(s, spec.sd/w)) if w > 0 else s
                           for s,w in zip(raw[1:],spans))
    return dict(parents=list(spec.parents),raw=list(raw),scaled=list(sd),
                spans=spans.tolist(),residual_sd=spec.sd)


def scaled_graph(base, points, names=None):
    """Change only terminal prior SD and optional subset of sharing alternatives."""
    spec = base.specs["terminal"]
    family = spec.effects
    names = family.names if names is None else tuple(names)
    sd = tuple(scale_rule(base,points)["scaled"])
    options = dict(zip(family.names,family.options))
    effects = replace(family,names=names,options=tuple(replace(options[n],sd=sd) for n in names),
                      prior=(1/len(names),)*len(names))
    terminal = replace(spec,effects=effects)
    return Graph(base.space,{b:[terminal if n.name=="terminal" else n for n in path]
                             for b,path in base.paths.items()},base.objective,base.constraints)


def build_graphs(pair, full_shared, full_private, points):
    return dict(scaled_pair=scaled_graph(pair,points),
                scaled_terminal_shared=scaled_graph(pair,points,("shared",)),
                scaled_terminal_private=scaled_graph(
                    # The private terminal option is supplied by the historical
                    # private graph, but its remaining nodes are those of pair.
                    Graph(pair.space,{b:[full_private.specs["terminal"] if n.name=="terminal" else n
                                         for n in path] for b,path in pair.paths.items()},
                          pair.objective,pair.constraints),points),
                scaled_full_shared=scaled_graph(full_shared,points),
                scaled_full_private=scaled_graph(full_private,points))


def _context():
    # Existing Windows development archive loader; lazy for portable CI.
    from experiments.validate_v011 import ROUTES as routes, data, graph_for, archive, digest
    if tuple(routes)!=ROUTES:
        raise ValueError("Unexpected development route set")
    return data,graph_for,archive,digest


@lru_cache(None)
def source():
    manifest=read(ARCHIVE/"manifest.json")
    config=manifest["source"]
    if set(config["folds"])!=set(map(str,ROUTES)) or config["seeds"]!=list(SEEDS):
        raise ValueError("Unexpected v012 source protocol")
    if any(manifest["experiment"][k]!=v for k,v in dict(
            methods=list(old.MODES),budget=old.BUDGET,initial=old.INITIAL,draws=old.DRAWS).items()):
        raise ValueError("Unexpected v012 experiment configuration")
    return config


@lru_cache(None)
def route_data(route):
    if route not in ROUTES:
        raise ValueError("Only registered development routes are allowed")
    data,graph_for,archive,digest=_context()
    base,points,bank,lookup,obs,valid=data(route)
    histories=[r["ids"] for r in archive(route)[6]]
    if digest([points,bank,histories])!=source()["inputs"][str(route)]:
        raise ValueError(f"Changed v012 archive: {route}")
    if len(points)!=len(lookup) or len(obs)!=len(points) or not valid:
        raise ValueError(f"Invalid archive: {route}")
    fraction=float(source()["folds"][str(route)]["fraction"])
    pair=old._graph(route,"trend_pair",fraction,graph_for)
    full_shared=old._graph(route,"shared_cv",fraction,graph_for)
    full_private=old._graph(route,"private_cv",fraction,graph_for)
    graphs=build_graphs(pair,full_shared,full_private,points)
    return base,points,bank,lookup,obs,valid,pair,graphs,fraction


def replay(graph,points,bank,lookup,obs,valid,seed):
    cfg=Config(seed=int(seed),initial=old.INITIAL,budget=old.BUDGET,
               draws=old.DRAWS,refine=0,strata_limit=84)
    opt=Optimizer(graph,cfg,revision=REVISION)
    opt.run(lambda p,i:bank[lookup[graph.space.key(p)]])
    ids=[lookup[graph.space.key(r["design"])] for r in opt.history]
    for j,(i,r) in enumerate(zip(ids,opt.history)):
        if (r["detail"]["candidates"]!=len(points)-j
                or r["objective"]!=obs[i][graph.objective]
                or r["feasible"]!=(i in valid)):
            raise ValueError("Candidate enumeration or objective changed")
    return dict(ids=ids,**_score(ids,valid,min(valid.values()),old.BUDGET),
                selection_s=float(sum(r["selection_s"] for r in opt.history)),
                terminal_weights=[r["detail"]["structures"]["terminal"]
                                  for r in opt.history[old.INITIAL:]])


def baseline(route,seed,points,valid,fraction):
    row=read(ARCHIVE/str(route)/f"{seed}.json")
    expected=dict(label=route,seed=seed,fraction=fraction,optimum=min(valid.values()),
                  grid_size=len(points),methods=list(old.MODES),budget=old.BUDGET,
                  initial=old.INITIAL,draws=old.DRAWS,revision=old.REVISION)
    if any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("v012 baseline metadata changed")
    old._validate_runs(row["runs"],len(points),valid,min(valid.values()))
    return row["runs"]


def validate(row,route,seed,points,valid,graphs,fraction,reference):
    expected=dict(route=route,seed=seed,fraction=fraction,optimum=min(valid.values()),
                  grid_size=len(points),revision=REVISION)
    if any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("v015 metadata changed")
    if row["replicated_ids"]!=reference["trend_pair"]["ids"] or set(row["runs"])!=set(NEW):
        raise ValueError("v015 baseline replication or methods")
    start=reference["trend_pair"]["ids"][:old.INITIAL]
    for mode,r in row["runs"].items():
        ids=r["ids"]
        if (len(ids)!=old.BUDGET or len(set(ids))!=len(ids) or ids[:old.INITIAL]!=start
                or any(type(i) is not int or not 0<=i<len(points) for i in ids)):
            raise ValueError("Invalid paired trajectory")
        if any(r.get(k)!=v for k,v in _score(ids,valid,min(valid.values()),old.BUDGET).items()):
            raise ValueError("Invalid score")
        if not math.isfinite(r["selection_s"]) or r["selection_s"]<0:
            raise ValueError("Invalid timing")
        names=set(graphs[mode].specs["terminal"].effects.names)
        if len(r["terminal_weights"])!=old.BUDGET-old.INITIAL:
            raise ValueError("Invalid weight history")
        for step in r["terminal_weights"]:
            if (set(step)!=names or not all(math.isfinite(v["log_evidence"]) and
                    math.isfinite(v["weight"]) and 0<=v["weight"]<=1 for v in step.values())
                    or not math.isclose(sum(v["weight"] for v in step.values()),1.,abs_tol=1e-12)):
                raise ValueError("Invalid weight values")
    return row


def block(job):
    root,route,seed=job
    _,points,bank,lookup,obs,valid,pair,graphs,fraction=route_data(route)
    ref=baseline(route,seed,points,valid,fraction)
    path=root/str(route)/f"{seed}.json"
    if path.exists():
        validate(read(path),route,seed,points,valid,graphs,fraction,ref)
        return route,seed
    raw=replay(pair,points,bank,lookup,obs,valid,seed)
    if raw["ids"]!=ref["trend_pair"]["ids"]:
        raise ValueError((route,seed,"v012 trend_pair replication mismatch"))
    row=dict(route=route,seed=seed,fraction=fraction,optimum=min(valid.values()),
             grid_size=len(points),revision=REVISION,replicated_ids=raw["ids"],
             runs={m:replay(g,points,bank,lookup,obs,valid,seed) for m,g in graphs.items()})
    validate(row,route,seed,points,valid,graphs,fraction,ref)
    write(path,row)
    return route,seed


def manifest():
    config=source()
    files=[*sorted((ROOT/"aacbo").glob("*.py")),
           *[ROOT/"examples"/n for n in ("otter.py","trend_otter.py","residual_otter.py",
                                      "grid_v06.py","grid_v07.py","grid_v08.py")],
           *[ROOT/"experiments"/n for n in ("validate_trend_pair_v012.py",
                "validate_mechanism_v013.py","validate_v011.py","residual.py","residual_fit.py",
                "launch_v010.py","pilot_v010.py")],Path(__file__),
           ARCHIVE/"manifest.json",
           *[ARCHIVE/str(t)/f"{s}.json" for t in ROUTES for s in SEEDS]]
    priors={}
    for t in ROUTES:
        _,pts,_,_,_,_,pair,graphs,_=route_data(t)
        priors[str(t)]=scale_rule(pair,pts)
    return dict(revision=REVISION,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                routes=list(ROUTES),seeds=list(SEEDS),modes=list(MODES),new=list(NEW),
                budget=old.BUDGET,initial=old.INITIAL,draws=old.DRAWS,priors=priors,
                folds=config["folds"],inputs={str(t):config["inputs"][str(t)] for t in ROUTES},
                hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in files})


def summarize(root,routes=ROUTES,seeds=SEEDS):
    rows={}
    for t in routes:
        _,pts,_,_,_,valid,_,graphs,fraction=route_data(t)
        for s in seeds:
            ref=baseline(t,s,pts,valid,fraction)
            row=validate(read(root/str(t)/f"{s}.json"),t,s,pts,valid,graphs,fraction,ref)
            rows[t,s]={**ref,**row["runs"]}
    def arr(mode,key,labels):
        return np.array([[rows[t,s][mode][key] for s in seeds] for t in labels],float)
    boot=np.random.default_rng(4150).integers(len(seeds),size=(10000,len(seeds)))
    def paired(m,b,key,labels):
        d=arr(m,key,labels)-arr(b,key,labels)
        if not np.isfinite(d).all(): return None
        return dict(mean=float(d.mean()),ci95=np.percentile(
            d.mean(axis=0)[boot].mean(axis=1),[2.5,97.5]).tolist(),
            worse=float((d>1e-9).mean()))
    def stats(m,labels):
        a=arr(m,"within005",labels)
        r=arr(m,"final_regret",labels)
        finite=np.isfinite(r)
        return dict(first005=float(a.mean()),
                    hits={str(n):int((a<=n).sum()) for n in (4,5,6,8,12)},
                    exact_hits=int((arr(m,"exact",labels)<=old.BUDGET).sum()),
                    exact_mean=float(arr(m,"exact",labels).mean()),
                    final_regret=float(r[finite].mean()) if finite.any() else None,
                    no_feasible=int((~finite).sum()),
                    selection_s=float(arr(m,"selection_s",labels).mean()))
    comparisons={m:{b:{k:paired(m,b,k,routes) for k in ("within005","final_regret")}
                    for b in MODES if b!=m} for m in NEW}
    return dict(blocks=len(rows),new_trajectories=len(rows)*len(NEW),
                replications=len(rows),historical_trajectories=len(rows)*len(old.MODES),
                methods={m:stats(m,routes) for m in MODES},comparisons=comparisons,
                per_route={str(t):{m:stats(m,(t,)) for m in MODES} for t in routes},
                caveat="Existing same-airframe development archives; seed intervals only.")


def execute(root,check=False):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    mp=root/"manifest.json"
    config=json.loads(json.dumps(manifest(),allow_nan=False))
    if mp.exists():
        if read(mp)!=config: raise ValueError("Manifest changed; do not mix runs")
    else:
        if any(root.glob("*/*.json")): raise ValueError("Checkpoints without manifest")
        write(mp,config)
    pairs=[(ROUTES[0],SEEDS[0]),(ROUTES[-1],SEEDS[1])] if check else [
        (t,s) for t in ROUTES for s in SEEDS]
    jobs=[(root,t,s) for t,s in pairs]
    with ProcessPoolExecutor(2,initializer=_worker_init) as pool:
        first=[]
        for j,item in enumerate(pool.map(block,jobs),1):
            first.append(item)
            if j%8==0 or j==len(jobs): print(f"v015 {j}/{len(jobs)} blocks",flush=True)
        if check:
            stamps={root/str(t)/f"{s}.json":(root/str(t)/f"{s}.json").stat().st_mtime_ns
                    for t,s in pairs}
            if list(pool.map(block,jobs))!=first or any(
                    p.stat().st_mtime_ns!=v for p,v in stamps.items()):
                raise ValueError("Resume changed checkpoint")
            print("CHECK PASSED",flush=True)
            return
    if set(root.glob("*/*.json"))!={root/str(t)/f"{s}.json" for t,s in pairs}:
        raise ValueError("Unexpected checkpoint set")
    result=summarize(root)
    write(root/"summary.json",result)
    for m,r in result["methods"].items():
        print(m,r["first005"],r["hits"]["12"],r["final_regret"],flush=True)
    print("DONE",result["blocks"],"blocks",result["new_trajectories"],"new trajectories",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("check","all"),nargs="?",default="check")
    args=p.parse_args()
    if os.name!="nt": raise SystemExit("Use the Windows development archive workstation.")
    from experiments.launch_v010 import bind
    import msvcrt
    bind("v0.15 route transfer")
    lock=ROOT/"results"/".v015-route.lock"
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open("a+b") as f:
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise SystemExit("Another v015 run is active.")
        if args.stage=="check":
            with TemporaryDirectory() as tmp: execute(Path(tmp)/"check",True)
        else: execute(OUT)


if __name__=="__main__":
    main()
