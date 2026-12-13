"""Validate proposed flight inputs without running the simulator."""
from itertools import product
import hashlib
import json
import platform
from statistics import NormalDist
import numpy as np
import scipy

from examples.otter import ROOT, parameters
from examples.grid_v08 import OUT, MISSIONS


def signature(d):
    # Round only solver geometry to absorb floating-point serialization noise.
    return (d["plane"],d.get("parallel"),d["speed"],d.get("climb",2.),
            round(d["distance"],6),d.get("points",5),d.get("cell_Ah"),d.get("cooling"))


def proposed():
    packs = {"nmc":(125,135,150,165,180),"lfp":(180,195,210,225,240)}
    for km,b in product((96,103,107,111),packs):
        for p,v,h in product(packs[b],(58.5,61.5,64.5,67.5),(2.25,2.75)):
            x = dict(branch=b,parallel=p,speed=v,climb=h)
            yield parameters(x,km)


def inputs():
    existing = set()
    for f in (ROOT/"results").rglob("*.jsonl"):
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            d = json.loads(line).get("design",{})
            if isinstance(d,dict) and {"plane","speed","distance"}<=d.keys():
                existing.add(signature(d))
    designs = list(proposed())
    keys = set(map(signature,designs))
    assert len(designs)==len(keys)==320 and min(d["distance"] for d in designs)>0
    return dict(count=len(keys),historical=len(existing),overlap=len(keys&existing),
                design_sha256=hashlib.sha256(json.dumps(designs,sort_keys=True).encode()).hexdigest())


def power():
    rows = [json.loads((OUT/f"{label}.json").read_text()) for label in MISSIONS]
    def hit(r,m):
        return next((i for i,x in enumerate(r["runs"][m]["values"],1)
                     if x is not None and x<=r["optimum"]*1.005),13)
    z = NormalDist().inv_cdf(.9875)+NormalDist().inv_cdf(.8)
    result = {}
    draws = np.random.default_rng(7621).integers(len(rows[0]),size=(10000,len(rows[0])))
    for m in rows[0][0]["runs"]:
        d = np.array([[hit(r,"compact")-hit(r,m) for r in group] for group in rows])
        sd = float(d.mean(axis=0).std(ddof=1))
        b = np.array([[r["runs"]["binary"]["hit"]-r["runs"][m]["hit"]
                       for r in group] for group in rows])
        result[m] = dict(tolerance_calls=float(np.mean([hit(r,m) for group in rows for r in group])),
                         tolerance_sd=sd, tolerance_difference_ci=np.quantile(
                             d.mean(axis=0)[draws].mean(axis=1),[.0125,.9875]).tolist(),
                         binary_exact_difference_ci=np.quantile(
                             b.mean(axis=0)[draws].mean(axis=1),[.025,.975]).tolist())
        if m in ("isolated","shared"):
            result[m]["estimated_seeds_for_one_call"] = int(np.ceil((z*sd)**2))
    return result


if __name__=="__main__":
    report = inputs()
    if all((OUT/f"{k}.json").exists() for k in MISSIONS):
        report["power"] = power()
    print(report)
    report["environment"] = dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    files = [*sorted((ROOT/"aacbo").glob("*.py")), *sorted((ROOT/"experiments").glob("compact*.py")),
             *(ROOT/"examples"/p for p in ("otter.py","grid_v07.py","grid_v08.py","effects_otter.py")),
             ROOT/"experiments"/"electric.py",ROOT/"experiments"/"campaign.py", OUT/"protocol.md"]
    report["sha256"] = {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (OUT/"preflight.json").write_text(json.dumps(report,indent=2))
