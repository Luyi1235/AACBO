"""Windows launcher and two single-core workers for the 20 DEV evaluations."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/"results"/"experiment_c_wing20"
BASE = 19.81**2/39
WINGS = [("ref",39.,BASE), ("S36",36.,BASE), ("S42",42.,BASE),
         ("AR9",39.,9.), ("AR11",39.,11.)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    for attempt in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.1)


def jobs():
    inputs = HERE/"inputs"
    expected = read(inputs/"manifest.json")["sha256"]
    keys = {f"DEV-{n:03d}-base-09": [] for n in range(4,8)}
    def selected(name):
        path = inputs/name
        if sha(path) != expected[name]:
            raise ValueError(f"Input checksum changed: {path}")
        with path.open(encoding="utf-8-sig", newline="") as f:
            return [r for r in csv.DictReader(f) if r["uid"] in keys]
    for leg in selected("segments.csv"):
        keys[leg["uid"]].append(dict(tag=leg["tag"], **{k:float(leg[k]) for k in
            ("start_m", "end_m", "vertical_mps", "dx_m", "tas_mps")}))
    records = {r["profile"]:r for r in selected("requests.csv")}
    result = []
    for variant, area, ar in WINGS:
        for profile in ("NMC1","LFP2","NMC2","LFP1"):
            r = records[profile]
            legs = keys[r["uid"]]
            assert len(legs) == 3+int(profile[-1]) and abs(sum(l["dx_m"] for l in legs)-102000)<.001
            result.append(dict(uid=profile+"_"+variant, source=r["uid"], profile=profile,
                               chem=r["chem"], parallel=int(r["parallel"]), points=9,
                               area=area, ar=ar, capacity_kWh=float(r["expected_kWh"]), legs=legs))
    assert len({j["uid"] for j in result}) == 20
    return result


def pin(cpu):
    import ctypes as ct
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    proc = ct.c_void_p(-1)
    mask = ct.c_size_t(1 << cpu)
    actual, system = ct.c_size_t(), ct.c_size_t()
    if not (kernel.SetProcessAffinityMask(proc, mask) and kernel.SetPriorityClass(proc, 0x4000)
            and kernel.GetProcessAffinityMask(proc, ct.byref(actual), ct.byref(system))
            and actual.value == mask.value):
        raise ct.WinError(ct.get_last_error())


def worker(slot, cpu):
    pin(cpu)
    info = read(OUT/"manifest.json")
    state = OUT/f"worker{slot}.json"
    def mark(status, uid=""):
        save(state, dict(status=status, uid=uid, cpu=cpu, pid=os.getpid(), since=time.time()))
    mark("loading")
    from experiment_c_20261218.wing_mda import evaluate
    for job in info["jobs"][slot::2]:
        uid = job["uid"]
        dest = OUT/(uid+".json")
        if dest.exists():
            if read(dest)["job"] != job:
                raise ValueError("Checkpoint mismatch")
            continue
        mark("solving", uid)
        print(time.ctime(), uid, "CPU",cpu, flush=True)
        start, tick = time.time(), time.process_time()
        try:
            response = evaluate(job)
            json.dumps(response, allow_nan=False)
        except Exception:
            save(OUT/(uid+".error.json"), dict(job=job, cpu=cpu, error=traceback.format_exc()))
            mark("error", uid)
            raise
        save(dest, dict(job=job, cpu=cpu, started=start, seconds=time.time()-start,
                        cpu_seconds=time.process_time()-tick, result=response))
        print(time.ctime(), uid, "saved", response["flags"], flush=True)
        if {"geometry","capacity","mass"} & set(response["flags"]):
            mark("check", uid)
            raise RuntimeError("Physical interface check required: "+uid)
    mark("done")


def run():
    from experiments.launch_v010 import NATIVE, bind
    import msvcrt
    import psutil
    import subprocess
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        bind("C / wing sensitivity")
        cpus = sorted(psutil.Process().cpu_affinity())
        src = ROOT.parent/"RCAIDE开发/.acceptance/rcaide-shallow"
        commit = subprocess.check_output([str(src.parent/"git/cmd/git.exe"),"-C",str(src),
                                          "rev-parse","HEAD"], text=True).strip()
        manifest = dict(jobs=jobs(), rcaide=commit, python=str(NATIVE),
                        evaluator=sha(HERE/"wing_mda.py"), launcher=sha(Path(__file__)))
        path = OUT/"manifest.json"
        if path.exists() and manifest != read(path):
            raise RuntimeError("Changed experiment; do not mix checkpoints.")
        save(path,manifest)
        status = dict(pid=os.getpid(), cpus=cpus, started=time.time(), state="running")
        save(OUT/"status.json",status)
        children = []
        try:
            for i,cpu in enumerate(cpus):
                with (OUT/f"worker{i}.log").open("a",encoding="utf8") as log:
                    child = subprocess.Popen([str(NATIVE),"-B","-u","-m","experiment_c_20261218.wing_run",
                                "worker",str(i),str(cpu)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                    children.append(child)
            status["codes"] = [p.wait() for p in children]
            status["state"] = "done" if not any(status["codes"]) else "stopped"
        except BaseException:
            status["state"] = "stopped"
            raise
        finally:
            status["ended"] = time.time()
            save(OUT/"status.json",status)


if __name__ == "__main__":
    if sys.argv[1:] == ["start"]:
        run()
    elif sys.argv[1:2] == ["worker"] and os.environ.get("AACBO_CPU_MASK"):
        worker(int(sys.argv[2]),int(sys.argv[3]))
    else:
        print("Input check only:", len(jobs()), "jobs")
