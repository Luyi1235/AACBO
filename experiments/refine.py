"""Re-evaluate selected designs on a finer time mesh, retaining all coarse results."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from campaign import params, checks

ROOT = Path(__file__).resolve().parents[1]/"results"


def repeat(job):
    from electric import record
    km, i = job
    path = ROOT/"refine"/f"{km}_{i:03}.jsonl"
    design = dict(params(i,km,True), points=9)
    row = json.loads(path.read_text()) if path.exists() else record(path, **design)
    assert row["design"] == design
    return km, i, checks(row,km), row.get("depletion_Wh"), row.get("min_soc")


if __name__ == "__main__":
    (ROOT/"refine").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        cases = [(km,i) for km in (95,105) for i in (4,5,36,37,39,44,45,12)]
        cases.extend((102,i) for i in (12,13,44,45,7,23,39,62))
        for result in pool.map(repeat, cases):
            print(result, flush=True)
