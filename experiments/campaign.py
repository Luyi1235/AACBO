"""Fixed ground distance, no wind. Separate persisted checkpoint per design."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from math import sqrt
import sys
import json

GRID = list(product(["nmc","lfp"], [140,160,180], [55.,60.,65.,70.], [2.,3.]))
NATIVE = [(chem, n, v, rate) for chem, counts in (("nmc",(125,145,165,185)),("lfp",(180,200,220,240)))
          for n,v,rate in product(counts, (56.,61.,66.,71.), (2.,3.))]
HOLDOUT = [(chem, n, v, rate) for chem, counts in (("nmc",(125,140,160,180)),("lfp",(180,200,225,245)))
           for n,v,rate in product(counts, (57.,62.,67.,72.), (2.,3.))]


def designs(km,native):
    return (HOLDOUT if km==102 else NATIVE) if native else GRID


def params(i, km, native=False):
    plane, parallel, speed, climb = designs(km,native)[i]
    horiz = sum(600/r*sqrt(speed**2-r**2) for r in (climb, 1.5))
    distance = km*1000-5000-horiz
    if distance <= 0:
        raise ValueError("Route too short")
    design = dict(plane=plane, parallel=parallel, speed=speed, climb=climb, distance=distance, points=5)
    if native:
        design["cell_Ah"] = 2.6 if plane=="lfp" else 3.8
    return design


def checks(row, km):
    if "error" in row:
        return ["exception"]
    legs = row["segments"].values()
    limits = {
        "solver": all(q["ok"] for q in legs),
        "range": abs(row["range_m"]-km*1000)<1.,
        "mass": row["mass_gap_kg"] < 1e-5 and abs(row["payload"]-100)<1e-6,
        "continuity": row["continuity_Wh"] < 1e-5,
        "power": all(min(s["power"])>0 and min(s["volts"])>0 for s in legs),
        "balance": row["depletion_Wh"] >= row["terminal_Wh"] > 0,
        "mtow": row["zfw"]<=row["mtow"],
        "throttle": all(min(s["throttle"])>=0 and max(s["throttle"])<=1 for s in legs),
        "reserve": row["min_soc"]>=.65,
    }
    return [name for name, valid in limits.items() if not valid]


def task(job):
    from electric import record
    out, i, km, native = job
    path = out / f"{i:03}.jsonl"
    if path.exists():
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["design"] != params(i, km, native):
            raise ValueError("Invalid checkpoint")
    else:
        row = record(path, **params(i, km, native))
    return i, checks(row, km)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    km = int(sys.argv[2])
    native = "--native" in sys.argv
    root.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=4) as workers:
        for i, flags in workers.map(task, [(root, i, km, native) for i in range(len(designs(km,native)))]):
            print(i, flags, flush=True)
