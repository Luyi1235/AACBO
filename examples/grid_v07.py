"""Fresh RCAIDE grid for conditional sharing. No response-dependent filtering."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import sys

from examples.otter import ROOT, CELLS, parameters, adapt

OUT = ROOT/"results/framework_v07"
MISSIONS = (101, 112)
PACKS = {"nmc": (125, 140, 150, 170), "lfp": (185, 200, 220, 240)}
SPEED = (59., 63., 67.)
CLIMB = (2.2, 2.8)
GRID = [dict(branch=b, parallel=p, speed=v, climb=h)
        for b, levels in PACKS.items() for p,v,h in product(levels, SPEED, CLIMB)]


def response(km, i, generate=False, *, grid=GRID, out=OUT):
    x = grid[i]
    path = out/f"native{km}"/f"{i:03}.jsonl"
    args = parameters(x, km)
    if generate and not path.exists():
        sys.path.insert(0, str(ROOT/"experiments"))
        from electric import record
        record(path, **args)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw["design"] != args:
        raise ValueError(path)
    data = adapt(raw, km)
    if "values" in data:
        kg, ah = CELLS[x["branch"]]
        n = x["parallel"]*120
        if max(abs(raw["battery_kg"]-1.42*n*kg), abs(raw["nominal_Wh"]-3.6*n*ah),
               abs(raw["zfw"]-raw["battery_kg"]-4127.804798157522)) > 1e-6:
            raise ValueError(path)
    return data


def job(args):
    return response(*args, generate=True).get("status", "complete")


if __name__ == "__main__":
    for km in MISSIONS:
        (OUT/f"native{km}").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4) as pool:
        states = list(pool.map(job, product(MISSIONS, range(len(GRID)))))
    print("complete", states.count("complete"), "of", len(states))
