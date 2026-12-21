"""New development grid. Raw MDA evaluation is separate from selection."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import sys

from examples.otter import ROOT, CELLS, adapt, parameters


OUT = ROOT/"results/framework_v05"
KM = 108
PACKS = {"nmc": (130, 145, 155, 175), "lfp": (195, 215, 235, 250)}
SPEED = (56., 60., 64.)
CLIMB = (2.25, 2.75)
GRID = [dict(branch=b, parallel=p, speed=v, climb=h)
        for b, levels in PACKS.items() for p,v,h in product(levels, SPEED, CLIMB)]


def raw(i, generate=False):
    file = OUT/"native108"/f"{i:03}.jsonl"
    x = GRID[i]
    d = parameters(x, km=KM)
    if file.exists():
        row = json.loads(file.read_text(encoding="utf-8"))
    elif generate:
        sys.path.insert(0, str(ROOT/"experiments"))
        from electric import record
        row = record(file, **d)
    else:
        raise FileNotFoundError(file)
    if row["design"] != d:
        raise ValueError(f"Input mismatch: {file}")
    result = adapt(row, KM)
    if "values" in result:
        kg, ah = CELLS[x["branch"]]
        p = x["parallel"]
        if (abs(row["battery_kg"]-p*120*1.42*kg)>1e-6 or
                abs(row["nominal_Wh"]-p*120*3.6*ah)>1e-6 or
                abs(row["zfw"]-row["battery_kg"]-4127.804798157522)>1e-6):
            raise ValueError(f"Physics mismatch: {file}")
    return result


def generate_one(i):
    return raw(i, True).get("status","complete")


if __name__ == "__main__":
    (OUT/"native108").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, status in enumerate(pool.map(generate_one, range(len(GRID)))):
            print(i, status, flush=True)
