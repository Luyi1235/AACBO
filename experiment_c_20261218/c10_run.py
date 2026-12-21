"""10 independent pairs of C4 runs (four methods each); use the original C4 worker."""
import csv
import os
import subprocess
import sys
import time
from unittest.mock import patch

from . import c4_problem as problem, c4_run as pilot
from .c4_run import METHODS, INIT, BUDGET, ROOT, HERE, read, save, sha

OUT = ROOT/"results/experiment_c_complex10"
STOP = OUT/"STOP"
# GA and random search seed each draw by seed+step. Keep those intervals disjoint.
SEEDS = tuple(713000 + 1000*i for i in range(10))
TOTAL = len(SEEDS)*pilot.TOTAL


def folder(seed):
    return OUT/f"seed_{seed}"


def plan():
    spec = pilot.manifest()
    if spec != read(pilot.OUT/"manifest.json"):
        raise ValueError("C4 implementation or simulator changed since the pilot")
    spec.pop("initial")
    spec.pop("seed")
    spec["hashes"]["c10_run.py"] = sha(HERE/"c10_run.py")
    blocks = []
    seen = set()
    for seed in SEEDS:
        with patch.object(problem,"SEED",seed):
            designs = problem.initial()
        assert len(designs)==INIT
        for b in problem.LEVELS:
            assert sum(x["branch"]==b for x in designs)==INIT//2
        for i,x in enumerate(designs):
            key=tuple(sorted(x.items()))
            assert key not in seen
            seen.add(key)
            problem.job(x,f"init_{i+1:02d}")
        blocks.append(dict(seed=seed,initial=designs))
    return dict(protocol=spec,blocks=blocks,total=TOTAL)


def propose(method, rows):
    """Read the exact posterior used for scoring; no second fit or change to selection."""
    if method not in ("AACBO","MixedBO"):
        return problem.propose(method,rows)
    from aacbo import Graph
    from aacbo.search import usability
    import numpy as np
    fitted=[]
    original=Graph.fit
    def capture(*args,**kwargs):
        post=original(*args,**kwargs)
        fitted.append(post)
        return post
    with patch.object(Graph,"fit",capture):
        x,detail=problem.propose(method,rows)
    post,=fitted
    samples=post.sample([x])
    energy=samples["terminal"][0]
    soc=.65-samples["reserve"][0]
    good=np.logical_and.reduce([samples[k][0]<=0 for k in post.graph.constraints])
    best=min((r["objective"] for r in rows if r["feasible"]),default=None)
    util=float(usability(post.graph.space,[x],rows)[0][0])
    p=dict(pred_J=float(energy.mean()),sd_J=float(energy.std()),
           pred_soc=float(soc.mean()),sd_soc=float(soc.std()),
           p_feasible=float(good.mean()),p_soc=float((soc>=.65).mean()),
           incumbent=best,usability=util,draws=int(energy.size))
    if best is not None:
        p.update(p_improve=float((energy<best).mean()),p_joint=float(((energy<best)&good).mean()))
        expected=float((np.maximum(best-energy,0)*good).mean())
    else:
        expected=p["p_feasible"]
    if method=="AACBO":
        p.update(pred_kg=float(samples["mass"].mean()),pred_soc_delta=float(samples["soc_delta"].mean()))
    assert abs(util*expected-detail["score"])<1e-7
    detail["forecast"]=p
    return x,detail


def worker(seed,slot,cpu):
    # Each process runs one seed/method, in its own interpreter. Preserve all pilot files.
    assert seed in SEEDS and 0<=slot<len(METHODS)
    pilot.pin(cpu)
    root=folder(seed)
    meta=read(root/"manifest.json")
    with patch.object(problem,"SEED",seed),patch.object(pilot,"OUT",root),\
         patch.object(pilot,"STOP",STOP),patch.object(pilot,"propose",propose):
        assert meta["seed"]==seed and meta["initial"]==problem.initial()
        pilot.worker(slot,cpu)


def verify(seed):
    root=folder(seed)
    meta=read(root/"manifest.json")
    initial=[read(root/f"init_{n:02d}.json") for n in range(1,INIT+1)]
    assert [v["row"]["design"] for v in initial]==meta["initial"]
    summary={}
    exports=[]
    for method in METHODS:
        trace=read(root/f"trace_{method}.json")
        assert len(trace)==BUDGET
        best=None
        for i,row in enumerate(trace,1):
            d=initial[i-1] if i<=INIT else read(root/f"{method}_{i:02d}.json")
            r=d["result"]
            assert d["row"]==row==problem.record(row["design"],r)
            assert r["fidelity"]=="Complex" and not set(r["flags"])-{"solver","balance"}
            fc=d["detail"].get("forecast",{})
            if i>INIT and method in METHODS[:2]:
                assert fc["incumbent"]==best and fc["draws"]==128
            if row["feasible"] and (best is None or row["objective"]<best):
                best=row["objective"]
            exports.append(dict(seed=seed,method=method,step=i,**row["design"],
                                status=row["status"],feasible=int(row["feasible"]),
                                J=row["objective"],best=best,soc=r["min_soc"],kg=r["kg"],
                                wing=r["wing_kg"],pack=r["pack_kg"],capacity=r["capacity_kWh"],
                                throttle=r["throttle_max"],issues="+".join(r["flags"] or r["violations"] or []),
                                seconds=d["seconds"],selection_s=d["selection_s"],**fc))
        summary[method]=dict(best=best,feasible=sum(r["feasible"] for r in trace[INIT:]),
                             failed=sum(r["status"]!="complete" for r in trace))
    fields=list(dict.fromkeys(k for row in exports for k in row))
    tmp=root/"trajectories.tmp"
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(exports)
    tmp.replace(root/"trajectories.csv")
    save(root/"verified.json",summary)
    return summary


def run_block(seed,cpus,python):
    root=folder(seed)
    children=[]
    try:
        for slot,method in enumerate(METHODS):
            with (root/f"{method}.log").open("a",encoding="utf8") as log:
                child=subprocess.Popen([python,"-X","utf8","-B","-u","-m",
                    "experiment_c_20261218.c10_run","worker",str(seed),str(slot),str(cpus[slot])],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                children.append(child)
        while any(c.poll() is None for c in children):
            if any(c.returncode not in (None,0) for c in children):
                STOP.touch()
            time.sleep(1)
        codes=[c.wait() for c in children]
        if STOP.exists() or any(codes):
            raise RuntimeError(f"Inspect {root}: {codes}")
    except BaseException:
        STOP.touch()
        for child in children:
            child.wait()
        raise


def start():
    import msvcrt,psutil
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if STOP.exists():
            raise RuntimeError("Review STOP and logs before restarting")
        for p in OUT.glob("seed_*/state_*.json"):
            old=read(p)
            if old["phase"] not in ("done","error","stopped") and psutil.pid_exists(old["pid"]):
                raise RuntimeError("A previous worker may still be active")
        meta=plan()
        for dest,data in [(OUT,meta)]+[(folder(b["seed"]),dict(meta["protocol"],**b)) for b in meta["blocks"]]:
            dest.mkdir(exist_ok=True)
            f=dest/"manifest.json"
            if f.exists() and data!=read(f):
                raise ValueError(f"Incompatible checkpoint: {dest}")
            save(f,data)
        cpus,loads=pilot.bind4()
        status=OUT/"status.json"
        st=dict(state="running",started=time.time(),pid=os.getpid(),cpus=cpus,loads=loads,completed=[])
        try:
            for seed in SEEDS:
                st.update(seed=seed,block_started=time.time())
                save(status,st)
                print(time.ctime(),seed,cpus,flush=True)
                if not (folder(seed)/"verified.json").exists():
                    run_block(seed,cpus,meta["protocol"]["python"])
                print(time.ctime(),seed,verify(seed),flush=True)
                st["completed"].append(seed)
            st["state"]="done"
        except BaseException:
            STOP.touch()
            st["state"]="stopped"
            raise
        finally:
            st["ended"]=time.time()
            save(status,st)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Validation must be enabled")
    if sys.argv[1:]==["start"]:
        start()
    elif sys.argv[1:2]==["worker"] and os.environ.get("AACBO_CPU_MASK"):
        worker(*map(int,sys.argv[2:]))
    elif sys.argv[1:]==["check"]:
        spec=plan()
        print("Preflight:",len(spec["blocks"]),"blocks,",spec["total"],"MDAs planned")
