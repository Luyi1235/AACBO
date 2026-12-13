"""Fresh pilot data; keep publication runs separate."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from examples.grid_v07 import response
from examples.otter import ROOT

OUT = ROOT/"results/framework_v08"
MISSIONS = (97, 109)
PACKS = {"nmc": (125, 135, 155, 175), "lfp": (180, 200, 215, 235)}
SPEED = (57.5, 60.5, 63.5, 66.5)
CLIMB = (2.15, 2.85)
GRID = [dict(branch=b, parallel=p, speed=v, climb=h)
        for b, levels in PACKS.items() for p,v,h in product(levels, SPEED, CLIMB)]


def row(km, i, generate=False):
    return response(km, i, generate, grid=GRID, out=OUT)


def job(args):
    return row(*args, generate=True).get("status","complete")


if __name__ == "__main__":
    for km in MISSIONS:
        (OUT/f"native{km}").mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:
        states = list(pool.map(job, product(MISSIONS,range(len(GRID)))))
    print("complete",states.count("complete"),"of",len(states))
