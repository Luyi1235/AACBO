"""Read-only C10 audit, including the raw quadrature. Python 3.10+, standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path
import runpy
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
C = ROOT / "results/experiment_c_complex10"
A = C / "analysis"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def table(name):
    with (A / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check():
    if not __debug__:
        raise RuntimeError("Run without -O; assertions must be enabled")
    meta = json.loads((A / "protocol.json").read_bytes())
    hashes = meta["protocol"]["hashes"]
    for name, expected in hashes.items():
        path = name.replace("\\", "/")
        if path == "c10_run.py":
            path = "experiment_c_20261218/" + path
        assert digest((ROOT / path).read_bytes()) == expected, path
    resume = json.loads((C / "interruption_721000/review.json").read_bytes())
    assert digest((ROOT / "experiment_c_20261218/c10_resume.py").read_bytes()) == resume["resume_sha"]
    seeds = {str(b["seed"]): b["initial"] for b in meta["blocks"]}
    traces = table("trajectories.csv")
    index = table("raw_index.csv")
    lookup = {(i["seed"], i["case"]): i for i in index}
    assert len(lookup) == len(index) == meta["total"] == 1560
    seen, failures = set(), set()
    with zipfile.ZipFile(C / "AACBO_C10_raw.zip") as z:
        assert len(z.namelist()) == len(set(z.namelist())) == 1561
        assert z.read("raw_index.csv") == (A / "raw_index.csv").read_bytes()
        for row in traces:
            step, seed = int(row["step"]), row["seed"]
            case = f"{'init' if step <= 12 else row['method']}_{step:02d}"
            key = (seed, case)
            entry = lookup[key]
            raw = z.read(f"seed_{seed}/{case}.json")
            assert digest(raw) == entry["sha256"], key
            seen.add(key)
            data = json.loads(raw)
            obs, result = data["row"], data["result"]
            assert entry["status"] == row["status"] == obs["status"], key
            if step <= 12:
                assert obs["design"] == seeds[seed][step - 1], key
            for k, v in obs["design"].items():
                assert row[k] == str(v), (key, k)
            forecast = data["detail"].get("forecast", {})
            assert bool(forecast) == (step > 12 and row["method"] in ("AACBO", "MixedBO"))
            for k, v in forecast.items():
                assert row[k] == ("" if v is None else str(v)), (key, k)
            legs = result["segments"]
            assert set(legs) == {"climb_1", "cruise", "reserve", "descent"}, key
            assert result["fidelity"] == "Complex"
            assert row["issues"] == "+".join(result["flags"] or result["violations"] or [])
            if result["flags"]:
                failures.add(key)
                assert entry["sha256"] == resume["failed_sha"]
                assert row["status"] == "failed" and not row["J"] and row["feasible"] == "0"
                assert result["objective_kWh"] is obs["objective"] is None
                continue
            assert row["status"] == "complete"
            energy = 0.
            for leg in legs.values():
                assert len(leg["weights_s"]) == len(leg["power_W"]) == 9
                energy += math.fsum(t * p for t, p in zip(leg["weights_s"], leg["power_W"])) / 3.6e6
            for recorded in (row["J"], result["terminal_kWh"], result["objective_kWh"], obs["objective"]):
                assert abs(float(recorded) - energy) < 1e-8, key
            soc = min(v for leg in legs.values() for v in leg["soc"])
            ok = soc >= .65 and result["kg"] <= 5670 and all(
                0 <= u <= 1 for leg in legs.values() for side in ("left", "right") for u in leg[side])
            assert soc == float(row["soc"]) and result["kg"] == float(row["kg"])
            assert ok == bool(int(row["feasible"])) == result["feasible"] == obs["feasible"], key
    assert seen == set(lookup) and failures == {("721000", "Random_35")}
    print(f"Source: {len(hashes)} protocol hashes + resume. Raw: {len(seen)} records, 1 failed.")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(A / "trajectories.csv", folder / "trajectories.csv")
        runpy.run_path(str(A / "c10_summary.py"))["summarize"](folder)
        outputs = [p for p in folder.glob("*.csv") if p.name != "trajectories.csv"]
        assert len(outputs) == 5
        for p in outputs:
            with p.open(encoding="utf-8-sig", newline="") as f:
                actual = list(csv.DictReader(f))
            expected = table(p.name)
            for a, b in zip(actual, expected, strict=True):
                assert a.keys() == b.keys()
                for k in a:
                    assert a[k] == b[k] or math.isclose(float(a[k]), float(b[k]), rel_tol=1e-12, abs_tol=1e-12), (p.name, k)
    print("Five published tables reproduced in a temporary directory.")


if __name__ == "__main__":
    check()
