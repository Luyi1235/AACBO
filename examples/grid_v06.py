"""Independent RCAIDE pilot grids for the component-sharing study."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import sys

from examples.otter import ROOT, parameters, adapt, CELLS

OUT = ROOT/"results/framework_v06"
MISSIONS = (98, 106)
PACKS = {"nmc": (130, 145, 160, 175), "lfp": (185, 205, 225, 245)}
SPEED = (58., 61., 64., 67.)
CLIMB = (2.1, 2.9)
GRID = [dict(branch=b,parallel=p,speed=v,climb=h)
        for b,packs in PACKS.items() for p,v,h in product(packs,SPEED,CLIMB)]


def response(km, i, generate=False):
    file = OUT/f"native{km}"/f"{i:03}.jsonl"
    x = GRID[i]
    args = parameters(x,km)
    if file.exists():
        row = json.loads(file.read_text(encoding="utf-8"))
    elif generate:
        sys.path.insert(0,str(ROOT/"experiments"))
        from electric import record
        row = record(file,**args)
    else:
        raise FileNotFoundError(file)
    if row["design"] != args:
        raise ValueError(file)
    result = adapt(row,km)
    if "values" in result:
        kg,ah = CELLS[x["branch"]]
        n = 120*x["parallel"]
        if max(abs(row["battery_kg"]-1.42*n*kg),abs(row["nominal_Wh"]-3.6*n*ah),
               abs(row["zfw"]-row["battery_kg"]-4127.804798157522)) > 1e-6:
            raise ValueError(f"Physics mismatch: {file}")
    return result


def job(args):
    return response(*args,generate=True).get("status","complete")


if __name__ == "__main__":
    for km in MISSIONS:
        (OUT/f"native{km}").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for i,status in enumerate(pool.map(job,product(MISSIONS,range(len(GRID))))):
            print(i,status,flush=True)
