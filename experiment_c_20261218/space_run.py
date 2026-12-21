"""C9 DEV runner: separate immutable manifest, two pinned workers."""
import os
import sys
import time
import traceback
from .space_plan import STAGES, TARGET, design
from .wing_run import HERE, ROOT, pin, read, save, sha

OUT = ROOT/"results"/"experiment_c_space96"


def prepare():
    import subprocess
    from experiments.launch_v010 import NATIVE
    src = ROOT.parent/"RCAIDE开发/.acceptance/rcaide-shallow"
    commit = subprocess.check_output([str(src.parent/"git/cmd/git.exe"),"-C",str(src),
                                      "rev-parse","HEAD"],text=True).strip()
    old = read(ROOT/"results/experiment_c_diag64/manifest.json")
    assert old["rcaide"] == commit and NATIVE.is_file() and str(NATIVE)==old["python"]
    files = ("space_run.py","space_plan.py","space_mda.py","plan.py","wing_run.py","diagnostic_mda.py")
    return dict(jobs=design(), objective=TARGET, rcaide=commit, python=str(NATIVE),
                hashes={k:sha(HERE/k) for k in files})


def worker(slot,cpu):
    pin(cpu)
    manifest = read(OUT/"manifest.json")
    state = OUT/f"worker{slot}.json"
    def mark(status,uid=""):
        save(state,dict(status=status,uid=uid,cpu=cpu,pid=os.getpid(),since=time.time()))
    mark("loading")
    uid = ""
    try:
        from .space_mda import evaluate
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
            if (set(r["flags"]) & {"geometry","capacity","mass","health","grid","basis"}
                    or (job["stage"]=="shape" and job["case"]=="ref" and not r["feasible"])):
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
        bind("C / 9-variable feasibility")
        cpus=sorted(psutil.Process().cpu_affinity())
        assert len(cpus)==2
        status=dict(pid=os.getpid(),cpus=cpus,started=time.time(),state="running")
        save(OUT/"status.json",status)
        children=[]
        try:
            for i,cpu in enumerate(cpus):
                with (OUT/f"worker{i}.log").open("a",encoding="utf8") as log:
                    child=subprocess.Popen([manifest["python"],"-X","utf8","-B","-u","-m",
                        "experiment_c_20261218.space_run","worker",str(i),str(cpu)],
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
        print("Input check:", len(prepare()["jobs"]),STAGES)
