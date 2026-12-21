"""Four pinned trajectories, barrier after 12 shared cold starts."""
import ctypes as ct
import os
import sys
import time
import subprocess
import traceback
from .wing_run import HERE,ROOT,pin,read,save,sha
from .c4_problem import METHODS,INIT,BUDGET,SEED,BOUNDS,LEVELS,initial,job,record,propose,evaluate

OUT=ROOT/"results/experiment_c_complex4"
STOP=OUT/"STOP"
TOTAL=INIT+len(METHODS)*(BUDGET-INIT)


def bind4():
    import psutil
    class Core(ct.Structure):
        _fields_=[("mask",ct.c_size_t),("relation",ct.c_int),("data",ct.c_ulonglong*2)]
    info=ct.windll.kernel32.GetLogicalProcessorInformation
    size=ct.c_ulong()
    info(None,ct.byref(size))
    items=(Core*(size.value//ct.sizeof(Core)))()
    if not info(items,ct.byref(size)):
        raise ct.WinError()
    proc=psutil.Process()
    allowed=proc.cpu_affinity()
    samples=[psutil.cpu_percent(interval=1,percpu=True) for _ in range(4)]
    busy=[sum(vals)/len(vals) for vals in zip(*samples)]
    groups=[]
    for c in items:
        if c.relation!=0:
            continue
        group=[i for i in range(len(busy)) if c.mask & (1<<i)]
        available=[i for i in group if i in allowed]
        if available:
            groups.append(dict(group=group,load=sum(busy[i] for i in group)/len(group),
                               cpu=min(available,key=busy.__getitem__)))
    groups.sort(key=lambda g:g["load"])
    cpus=[g["cpu"] for g in groups[:4]]
    assert len(set(cpus))==4
    proc.cpu_affinity(cpus)
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert set(proc.cpu_affinity())==set(cpus)
    for lib in ("OMP","MKL","OPENBLAS","BLIS","NUMEXPR"):
        os.environ[lib+"_NUM_THREADS"]="1"
    os.environ.update(MPLBACKEND="Agg",VECLIB_MAXIMUM_THREADS="1",
                      AACBO_CPU_MASK=str(sum(1<<i for i in cpus)))
    return cpus,groups


def path(m,i):
    return OUT/f"{'init' if i<INIT else m}_{i+1:02d}.json"


def worker(slot,cpu):
    pin(cpu)
    method=METHODS[slot]
    manifest=read(OUT/"manifest.json")
    state=OUT/f"state_{method}.json"
    def mark(phase,step=0):
        save(state,dict(phase=phase,step=step,cpu=cpu,pid=os.getpid(),since=time.time()))
    def solve(i,x,detail,selection_s):
        dest=path(method,i)
        j=job(x,dest.stem)
        mark("solving",i+1)
        print(time.ctime(),j["uid"],x,flush=True)
        tic=time.time()
        r=evaluate(j)
        row=record(x,r)
        data=dict(job=j,row=row,result=r,selection_s=selection_s,detail=detail,
                  cpu=cpu,started=tic,seconds=time.time()-tic)
        save(dest,data)
        print(time.ctime(),j["uid"],r["fidelity"],r["flags"],r["violations"],flush=True)
        if set(r["flags"])-{"solver","balance"}:
            raise RuntimeError(f'Invalid MDA: {r["flags"]}')
        return row
    try:
        mark("loading")
        from . import space_mda
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            for i in range(slot,INIT,4):
                if STOP.exists():
                    return
                if not path(method,i).exists():
                    solve(i,manifest["initial"][i],dict(phase="initial"),0.)
            mark("waiting")
            while not all(path(method,i).exists() for i in range(INIT)):
                if STOP.exists():
                    return
                time.sleep(.5)
            rows=[]
            for i in range(BUDGET):
                if STOP.exists():
                    mark("stopped",i+1)
                    return
                dest=path(method,i)
                if dest.exists():
                    data=read(dest)
                    row=data["row"]
                    assert data["result"]["fidelity"]=="Complex"
                    assert not set(data["result"]["flags"])-{"solver","balance"}
                    if i<INIT:
                        assert row["design"]==manifest["initial"][i]
                else:
                    mark("selecting",i+1)
                    tic=time.perf_counter()
                    x,detail=propose(method,rows)
                    assert all(r["design"]!=x for r in rows)
                    row=solve(i,x,detail,time.perf_counter()-tic)
                rows.append(row)
                if i>=INIT-1:
                    save(OUT/f"trace_{method}.json",rows)
            mark("done",BUDGET)
    except BaseException:
        STOP.touch()
        mark("error")
        traceback.print_exc()
        raise


def manifest():
    import json
    from experiments.launch_v010 import NATIVE
    src=ROOT.parent/"RCAIDE开发/.acceptance/rcaide-shallow"
    commit=subprocess.check_output([str(src.parent/"git/cmd/git.exe"),"-C",str(src),
                                    "rev-parse","HEAD"],text=True).strip()
    files=[*ROOT.glob("aacbo/*.py"),ROOT/"examples/layer2_otter.py",ROOT/"examples/trend_otter.py",
           *(HERE/f"{n}.py" for n in ("c4_run","c4_problem","space_mda","space_plan","plan","wing_run"))]
    wing=src/"RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/General_Aviation/FLOPS/compute_wing_weight.py"
    m=dict(methods=METHODS,budget=BUDGET,seed=SEED,initial=initial(),bounds=BOUNDS,levels=LEVELS,
           total=TOTAL,grid=[20,10],points=9,fidelity="Complex",stations=50,strut=0,
           objective="terminal_kWh",python=str(NATIVE),rcaide=commit,wing_sha=sha(wing),
           hashes={str(f.relative_to(ROOT)):sha(f) for f in files})
    assert NATIVE.is_file() and len(m["initial"])==INIT
    for i,x in enumerate(m["initial"]):
        job(x,str(i))
    return json.loads(json.dumps(m))


def start():
    import msvcrt,psutil
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if STOP.exists():
            raise RuntimeError("Inspect STOP before restart")
        m=manifest()
        meta=OUT/"manifest.json"
        if meta.exists() and read(meta)!=m:
            raise RuntimeError("Checkpoint signature changed")
        for p in OUT.glob("state_*.json"):
            w=read(p)
            if w["phase"]!="done" and psutil.pid_exists(w["pid"]):
                raise RuntimeError("Worker still active")
        save(meta,m)
        cpus,groups=bind4()
        state=dict(pid=os.getpid(),cpus=cpus,loads=groups,started=time.time(),state="running")
        save(OUT/"status.json",state)
        children=[]
        try:
            for i,method in enumerate(METHODS):
                with (OUT/f"{method}.log").open("a",encoding="utf8") as log:
                    children.append(subprocess.Popen([m["python"],"-X","utf8","-B","-u","-m",
                        "experiment_c_20261218.c4_run","worker",str(i),str(cpus[i])],
                        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS))
            while any(c.poll() is None for c in children):
                if any(c.returncode not in (None,0) for c in children):
                    STOP.touch()
                time.sleep(1)
            state["codes"]=[c.wait() for c in children]
            assert not STOP.exists() and not any(state["codes"])
            for method in METHODS:
                rows=read(OUT/f"trace_{method}.json")
                assert len(rows)==BUDGET and [r["design"] for r in rows[:INIT]]==m["initial"]
                assert all(path(method,i).exists() for i in range(BUDGET))
            state["state"]="done"
        except BaseException:
            STOP.touch()
            state["state"]="stopped"
            raise
        finally:
            state["ended"]=time.time()
            save(OUT/"status.json",state)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Validation must be enabled")
    if sys.argv[1:]==["start"]:
        start()
    elif sys.argv[1:2]==["worker"] and os.environ.get("AACBO_CPU_MASK"):
        worker(int(sys.argv[2]),int(sys.argv[3]))
