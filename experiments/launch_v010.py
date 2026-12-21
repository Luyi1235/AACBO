"""Windows entry point. Bind the launcher before importing numerical libraries."""
import argparse
import ctypes as ct
import msvcrt
import os
from pathlib import Path
import subprocess
import sys

import psutil

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT.parent/"RCAIDE开发/.acceptance/venv-scipy115/Scripts/python.exe"


def bind(version="v0.10"):
    # Windows x64 SYSTEM_LOGICAL_PROCESSOR_INFORMATION (one processor group).
    class Core(ct.Structure):
        _fields_ = [("mask",ct.c_size_t),("relation",ct.c_int),("data",ct.c_ulonglong*2)]

    info = ct.windll.kernel32.GetLogicalProcessorInformation
    size = ct.c_ulong()
    info(None,ct.byref(size))
    items = (Core*(size.value//ct.sizeof(Core)))()
    if not info(items,ct.byref(size)):
        raise ct.WinError()
    p = psutil.Process()
    allowed = p.cpu_affinity()
    busy = psutil.cpu_percent(interval=1,percpu=True)
    groups = [[i for i in allowed if c.mask & (1<<i)] for c in items if c.relation==0]
    groups = sorted((g for g in groups if g),key=lambda g:sum(busy[i] for i in g)/len(g))
    if len(groups)<2:
        raise RuntimeError("Two distinct available physical cores are required.")
    cpus = sorted(min(g,key=busy.__getitem__) for g in groups[:2])
    p.cpu_affinity(cpus)
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if sorted(p.cpu_affinity())!=cpus:
        raise RuntimeError("Could not bind to two logical processors")
    os.environ["AACBO_CPU_MASK"] = str(sum(1<<i for i in cpus))
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
                "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    print("AACBO",version,"| logical CPUs",cpus,"| below normal | 2 x 1 thread",flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=["check","1","2","3","all"],nargs="?",default="all")
    stage = ap.parse_args().stage
    bind()
    with (ROOT/"results/.v010.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise SystemExit("Another v0.10 experiment is running. Do not launch twice.")
        from experiments import pilot_v010 as pilot
        pilot.preflight()
        def native(action):
            subprocess.run([str(NATIVE),"-B","-m","experiments.pilot_v010",action],
                           cwd=ROOT,check=True)
        if stage=="check":
            native("check")
            pilot.check()
            print("CHECK PASSED. No RCAIDE designs evaluated.")
            return
        if stage in ("all","2"):
            native("check")
        pilot.manifest()
        for number in ([1,2,3] if stage=="all" else [int(stage)]):
            if number==2:
                native("solve")
            pilot.execute(number)
        print("DONE:",stage,"|",pilot.OUT,flush=True)


if __name__=="__main__":
    main()
