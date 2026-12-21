"""C64 DEV: immutable paired inputs, two pinned Windows workers. No import-time MDA."""
from collections import Counter
import json
import os
import sys
import time
import traceback

from .plan import CELLS, geometry, segments
from .wing_run import HERE, ROOT, OUT as OLD, jobs as wing_jobs, pin, read, save, sha

OUT = ROOT/"results"/"experiment_c_diag64"
GRID = [10,5]
FINE = [16,8]
STAGES = {"health":4, "split":2, "match":4, "time":12, "grid":12, "climb":30}


def design():
    old = {j["uid"]:j for j in wing_jobs()}
    result = []

    def add(stage, name, chem, speed, c1, c2=None, f=None, wing="ref", equal_mass=False):
        profile = chem.upper()+("1" if c2 is None else "2")
        base = old[profile+"_"+wing]
        p = (150 if chem=="nmc" else 240) if equal_mass else base["parallel"]
        uid = "_".join((stage,name,chem))
        points = 17 if stage=="time" else 9
        r = dict(uid=uid,profile=profile,chem=chem,parallel=p,speed=speed,climb1=c1,
                 climb2=c2,switch_fraction=f,points=points)
        g = geometry(r,"DEV",equal_split=c1==c2)
        legs = [{k:l[k] for k in base["legs"][0]} for l in segments({**r,**g})]
        job = dict(**r, stage=stage, case=name, wing=wing, area=base["area"], ar=base["ar"],
                   capacity_kWh=g["expected_kWh"], climb_s=g["climb_s"], legs=legs,
                   fixed_health=stage in ("health","climb","match"),
                   grid=FINE if stage=="grid" else GRID)
        if stage in ("time","grid") or (stage=="health" and c2 is None):
            assert legs==base["legs"]
            job["paired_wing20"]=base["uid"]
        if stage=="climb":
            assert abs(g["climb_s"]-312.5)<1e-6
        assert 0 < g["cruise_m"] and abs(sum(l["dx_m"] for l in legs)-102000)<1e-5
        result.append(job)

    def pair(stage,name,speed,*rates,**kw):
        for d in (("nmc","lfp") if len(result)%4==0 else ("lfp","nmc")):
            add(stage,name,d,speed,*rates,**kw)

    pair("health","single",64.5,3.)
    pair("split","equal",64.5,3.,3.,.5)
    pair("health","equal",64.5,3.,3.,.5)
    pair("climb","mid_two",64.5,3.,2.,.5)
    pair("match","single",64.5,3.,equal_mass=True)
    pair("match","two",64.5,3.,2.,.5,equal_mass=True)
    for stage in ("time","grid"):
        for wing in ("ref","S42","AR11"):
            pair(stage,wing+"1",64.5,3.,wing=wing)
            pair(stage,wing+"2",64.5,3.,2.,.5,wing=wing)
    for key,speed in (("mid",64.5),("low",56.),("high",73.)):
        pair("climb",key+"_one",speed,2.4)
        pair("climb",key+"_equal",speed,2.4,2.4,.5)
        if key!="mid":
            pair("climb",key+"_two",speed,3.,2.,.5)
        pair("climb",key+"_strong",speed,3.6,1.8,.5)
        pair("climb",key+"_late",speed,3.6,1.44,2/3)
    assert Counter(j["stage"] for j in result)==STAGES
    assert len({j["uid"] for j in result})==64
    assert len({json.dumps([j[k] for k in ("chem","parallel","legs","grid","points","wing","fixed_health")])
                for j in result})==64
    assert abs(150*CELLS["nmc"][0]-240*CELLS["lfp"][0])<1e-12
    return result


def prepare():
    import subprocess
    from experiments.launch_v010 import NATIVE
    src = ROOT.parent/"RCAIDE开发/.acceptance/rcaide-shallow"
    commit = subprocess.check_output([str(src.parent/"git/cmd/git.exe"),"-C",str(src),
                                      "rev-parse","HEAD"],text=True).strip()
    old = read(OLD/"manifest.json")
    assert old["rcaide"]==commit and old["evaluator"]==sha(HERE/"wing_mda.py")
    assert old["jobs"]==wing_jobs() and NATIVE.is_file() and str(NATIVE)==old["python"]
    baseline = {}
    for j in old["jobs"]:
        if j["uid"].split("_")[1] in ("ref","S42","AR11"):
            path = OLD/(j["uid"]+".json")
            assert read(path)["job"]==j
            baseline[j["uid"]]=sha(path)
    assert len(baseline)==12
    return dict(jobs=design(),rcaide=commit,python=str(NATIVE),baseline=baseline,
                hashes={k:sha(HERE/k) for k in ("diagnostics.py","diagnostic_mda.py","plan.py","wing_run.py")})


def worker(slot,cpu):
    pin(cpu)
    manifest = read(OUT/"manifest.json")
    state = OUT/f"worker{slot}.json"
    def mark(status,uid=""):
        save(state,dict(status=status,uid=uid,cpu=cpu,pid=os.getpid(),since=time.time()))
    mark("loading")
    uid = ""
    try:
        from .diagnostic_mda import evaluate
        for job in manifest["jobs"][slot::2]:
            uid=job["uid"]
            dest=OUT/(uid+".json")
            if dest.exists():
                if read(dest)["job"]!=job:
                    raise ValueError("Checkpoint mismatch")
                continue
            if (OUT/"STOP").exists():
                mark("check",uid)
                return
            mark("solving",uid)
            print(time.ctime(),uid,cpu,flush=True)
            tic,tick=time.time(),time.process_time()
            r=evaluate(job)
            save(dest,dict(job=job,cpu=cpu,started=tic,seconds=time.time()-tic,
                           cpu_seconds=time.process_time()-tick,result=r))
            print(time.ctime(),uid,"saved",r["flags"],flush=True)
            if set(r["flags"]) & {"geometry","capacity","mass","health","grid","basis"}:
                (OUT/"STOP").touch()
                mark("check",uid)
                return
        mark("done")
    except Exception:
        (OUT/"STOP").touch()
        mark("error",uid)
        save(OUT/((uid or f"worker{slot}")+".error.json"),dict(error=traceback.format_exc(),cpu=cpu))
        raise


def start():
    import msvcrt
    import psutil
    import subprocess
    from experiments.launch_v010 import bind
    manifest=prepare()
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if (OUT/"STOP").exists():
            raise RuntimeError("Review STOP and worker logs before resuming")
        path=OUT/"manifest.json"
        if path.exists() and manifest!=read(path):
            raise RuntimeError("Do not mix checkpoints")
        for i in range(2):
            prior=OUT/f"worker{i}.json"
            if prior.exists():
                prev=read(prior)
                if prev["status"] in ("loading","solving") and psutil.pid_exists(prev["pid"]):
                    raise RuntimeError("Worker still active")
        save(path,manifest)
        bind("C / climb and battery diagnostics")
        cpus=sorted(psutil.Process().cpu_affinity())
        assert len(cpus)==2
        status=dict(pid=os.getpid(),cpus=cpus,started=time.time(),state="running")
        save(OUT/"status.json",status)
        children=[]
        try:
            for i,cpu in enumerate(cpus):
                with (OUT/f"worker{i}.log").open("a",encoding="utf8") as log:
                    child=subprocess.Popen([manifest["python"],"-X","utf8","-B","-u","-m",
                        "experiment_c_20261218.diagnostics","worker",str(i),str(cpu)],
                        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                    children.append(child)
            status["codes"]=[child.wait() for child in children]
            complete=all((OUT/(j["uid"]+".json")).is_file() for j in manifest["jobs"])
            status["state"]="done" if complete and not any(status["codes"]) and not (OUT/"STOP").exists() else "stopped"
        except BaseException:
            (OUT/"STOP").touch()
            status["state"]="stopped"
            raise
        finally:
            status["ended"]=time.time()
            save(OUT/"status.json",status)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Input validation must be enabled")
    if sys.argv[1:]==["start"]:
        start()
    elif sys.argv[1:2]==["worker"] and os.environ.get("AACBO_CPU_MASK"):
        worker(int(sys.argv[2]),int(sys.argv[3]))
    else:
        print("Input check:", Counter(j["stage"] for j in prepare()["jobs"]))
