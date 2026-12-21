"""Resume after reviewing one recorded nonconvergence. Leave the frozen pilot intact."""
import csv
import os
import subprocess
import sys
import time
from unittest.mock import patch
from . import c10_run as run
from .c10_run import OUT, STOP, SEEDS, folder, pilot, problem, read, save, sha

SEED=721000
BLOCK=folder(SEED)
FAILED=BLOCK/"Random_35.json"
EXPECTED="4dd5b307e7a0fd37815fe2b30d2a70d736e88dd94ad1d5ae2002847418f09b30"


def validate_failure():
    assert sha(FAILED)==EXPECTED
    d=read(FAILED)
    assert d["result"]["flags"]==["solver","balance","energy"]
    assert not d["result"]["segments"]["climb_1"]["ok"]
    assert d["row"]["status"]=="failed" and not d["row"]["feasible"] and d["row"]["objective"] is None
    hist=read(BLOCK/"trace_Random.json")[:34]
    with patch.object(problem,"SEED",SEED):
        assert problem.propose("Random",hist)[0]==d["row"]["design"]


def tail(slot,cpu):
    pilot.pin(cpu)
    from . import space_mda
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1),patch.object(problem,"SEED",SEED):
        for i in range(36+slot,49,4):
            if STOP.exists():
                return
            path=BLOCK/f"Random_{i:02d}.json"
            if path.exists():
                continue
            # Random uses only len(history); verify every draw against real history at merge.
            tic=time.time()
            x,detail=problem.propose("Random",[None]*(i-1))
            selection=time.time()-tic
            j=problem.job(x,path.stem)
            tic=time.time()
            print(i,x,flush=True)
            r=problem.evaluate(j)
            save(path,dict(job=j,row=problem.record(x,r),result=r,selection_s=selection,
                           detail=detail,cpu=cpu,started=tic,seconds=time.time()-tic))
            assert not set(r["flags"])-{"solver","balance"}


def merge():
    validate_failure()
    exports=[]
    summary={}
    initial=read(BLOCK/"manifest.json")["initial"]
    for method in run.METHODS:
        hist=[]
        best=None
        for i in range(1,49):
            p=BLOCK/f"{'init' if i<=12 else method}_{i:02d}.json"
            raw=read(p)
            row,r=raw["row"],raw["result"]
            x=row["design"]
            assert raw["job"]==problem.job(x,p.stem) and row==problem.record(x,r)
            assert r["fidelity"]=="Complex" and (p==FAILED or not set(r["flags"])-{"solver","balance"})
            if i<=12:
                assert x==initial[i-1]
            elif method=="Random":
                with patch.object(problem,"SEED",SEED):
                    assert problem.propose(method,hist)[0]==x
            fc=raw["detail"].get("forecast",{})
            if i>12 and method in run.METHODS[:2]:
                assert fc["incumbent"]==best and fc["draws"]==128
            if row["feasible"] and (best is None or row["objective"]<best):
                best=row["objective"]
            valid=row["status"]=="complete"
            exports.append(dict(seed=SEED,method=method,step=i,**x,status=row["status"],
                feasible=int(row["feasible"]),J=row["objective"],best=best,soc=r["min_soc"] if valid else None,
                kg=r["kg"],wing=r["wing_kg"],pack=r["pack_kg"],capacity=r["capacity_kWh"],
                throttle=r["throttle_max"] if valid else None,issues="+".join(r["flags"] or r["violations"] or []),
                seconds=raw["seconds"],selection_s=raw["selection_s"],**fc))
            hist.append(row)
        trace=BLOCK/f"trace_{method}.json"
        prev=read(trace)
        assert hist[:len(prev)]==prev
        if method=="Random":
            save(trace,hist)
        else:
            assert len(prev)==48
        summary[method]=dict(best=best,feasible=sum(r["feasible"] for r in hist[12:]),
                             failed=sum(r["status"]!="complete" for r in hist))
    tmp=BLOCK/"trajectories.tmp"
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in exports for k in row)))
        w.writeheader()
        w.writerows(exports)
    tmp.replace(BLOCK/"trajectories.csv")
    save(BLOCK/"verified.json",summary)


def start():
    import msvcrt,psutil
    with (OUT/"run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        status=OUT/"status.json"
        old=read(status)
        assert old["state"]=="stopped" and old["completed"]==list(SEEDS[:8])
        assert not psutil.pid_exists(old["pid"])
        assert not any(psutil.pid_exists(read(p)["pid"]) for p in BLOCK.glob("state_*.json"))
        meta=run.plan()
        assert meta==read(OUT/"manifest.json")
        validate_failure()
        archive=OUT/"interruption_721000"
        archive.mkdir(exist_ok=True)
        save(archive/"status.json",old)
        state=BLOCK/"state_Random.json"
        save(archive/"state_Random.json",read(state))
        save(archive/"trace_Random.json",read(BLOCK/"trace_Random.json"))
        save(archive/"review.json",dict(failed_sha=EXPECTED,action="charge as failed, no objective, no retry",
                                       resume_sha=sha(run.HERE/"c10_resume.py")))
        cpus,loads=pilot.bind4()
        python=meta["protocol"]["python"]
        now=time.time()
        st=dict(state="running",pid=os.getpid(),seed=SEED,cpus=cpus,loads=loads,completed=list(SEEDS[:8]),
                started=now-(old["ended"]-old["started"]),block_started=now,resumed=now,original_start=old["started"])
        STOP.rename(archive/"STOP")
        try:
            save(status,st)
            children=[]
            for i,cpu in enumerate(cpus):
                with (archive/f"tail_{i}.log").open("a",encoding="utf8") as log:
                    children.append(subprocess.Popen([python,"-X","utf8","-B","-u","-m",
                        "experiment_c_20261218.c10_resume","tail",str(i),str(cpu)],
                        cwd=run.ROOT,stdout=log,stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS))
            while True:
                n=len(list(BLOCK.glob("Random_??.json")))+12
                save(state,dict(phase="solving",step=min(48,n+1),pid=os.getpid(),cpu=cpus[0],
                                since=now,tail_count=n,tail_cpus=cpus))
                if all(c.poll() is not None for c in children):
                    break
                time.sleep(1)
            assert all(c.wait()==0 for c in children)
            merge()
            save(state,dict(phase="done",step=48,pid=os.getpid(),cpu=cpus[0],since=time.time()))
            st["completed"].append(SEED)
            st.update(seed=SEEDS[-1],block_started=time.time())
            save(status,st)
            run.run_block(SEEDS[-1],cpus,python)
            run.verify(SEEDS[-1])
            st["completed"].append(SEEDS[-1])
            st["state"]="done"
        except BaseException:
            STOP.touch()
            st["state"]="stopped"
            raise
        finally:
            st["ended"]=time.time()
            save(status,st)


if __name__=="__main__" and __debug__:
    if sys.argv[1:]==["start"]:
        start()
    elif sys.argv[1:2]==["tail"] and os.environ.get("AACBO_CPU_MASK"):
        tail(*map(int,sys.argv[2:]))
