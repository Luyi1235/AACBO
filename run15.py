"""Run the pinned V15 experiment, verify each stage and optionally stage public result files."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.dont_write_bytecode = True
import full15 as v
from confirm12.worker import check, anchor_jobs

v.configure()
m = v.m
SOLVER = "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469"
STAGES = {"pilot": (3, 24, 396), "full": (12, 48, 4464)}


def require(ok, why):
    if not ok:
        raise RuntimeError(str(why))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def preflight():
    require(__debug__, "Run without -O")
    for line in (ROOT / "V15.sha256").read_text().splitlines():
        sha, name = line.split("  ", 1)
        require(digest(ROOT / name) == sha, "Source mismatch " + name)
    meta = v.protocol()
    require(meta["solver"] == SOLVER and len(v.ARMS) == 10, "Unexpected solver or method count")
    for stage, (count, end, cost) in STAGES.items():
        require(m.STAGES[stage] == (count, end) and m.COST(count, end) == cost, stage)
        print(f"{stage}: {count} seeds x 10 arms, N{end}, {cost} design evaluations + 2 anchors")
    # Use synthetic rows only for this in-memory smoke test. Never write them to output.
    from v13.test_machine import fixture
    for seed in v.SEEDS:
        require({m.model.groups(x)[3] for x in m.f.initial(seed)} == set(range(6)), seed)
    seed = v.SEEDS[0]
    xs = m.f.initial(seed)
    hist = [m.f.c.record(x, fixture(m.f.c.job(x, "offline"))) for x in xs]
    for arm in v.ARMS:
        point, info = v.suggest(seed, arm, 13, hist)
        require(point not in xs and info["candidates"] == 406, "Preflight failure " + arm)
        json.dumps([point, info], allow_nan=False)
        if arm in ("V14", "Local", "FixedNoise"):
            require("joint_weights" not in info, arm)
        else:
            for node, w in info["joint_weights"].items():
                marg = info["weights"][node]
                require(len(w)==8 and min(w)>=0 and abs(sum(w)-1)<1e-10, node)
                require(all(abs(w[j]+w[j+4]-marg[j])<1e-10 for j in range(4)), arm)
                if arm in ("All", "State", "Pair"):
                    slot = 3 if arm=="Pair" else 2 if arm=="State" and node=="depletion" else 0
                    require(abs(marg[slot]-1)<1e-10, arm)
    # A paid incumbent may center a local fit without consuming a new query.
    from v15.search import make_menu, fit
    for h0 in (hist, [dict(r, feasible=False) for r in hist]):
        _, h, best, post = fit(h0, 27)
        menu, t, source, starts = make_menu(post, h, best, seed, "V15")
        key = post.graph.space.key
        require(len({key(x) for x in menu})==len(t)==406 and len(starts)==3, "Menu budget")
        require(not set(map(key, menu)).intersection(map(key, xs)) and "observed" not in source, "Paid point")
        for x in menu:
            m.f.c.job(x, "check")
    print("Source hashes, 12 initial designs per seed, all 10 proposal paths OK")
    return meta


def anchors(out):
    for path, x, tag, ref in anchor_jobs(out):
        require(digest(path) == path.with_suffix(".sha256").read_text().strip(), path)
        check(path, x, tag, ref)
    print("Both physical RCAIDE anchors verified")


def verify(out, stage, meta):
    count, end, cost = STAGES[stage]
    seeds = list(v.SEEDS[:count])
    manifest = m.f.read(out / "manifest.json")
    for k in ("solver", "sha256", "v15_sha256", "seeds", "arms", "primary", "candidates", "budget", "initial", "architecture_contrasts", "tie_kWh", "draws"):
        require(manifest[k] == meta[k], "Wrong experiment field " + k)
    done = m.f.read(out / "analysis" / f"s{count}_N{end}" / "done.json")
    require(done == dict(budget=end, seeds=seeds, arms=list(v.ARMS), distinct_jobs=cost, anchors=2), done)
    raw = {f"raw/{seed}/{a}_{n:02}.json" for seed in seeds for n in range(1, end + 1)
           for a in (("init",) if n <= 12 else v.ARMS)}
    require(len(raw) == cost, "Budget mismatch")
    # Verify all parent chains, designs, solver outputs, constraint labels and segment sums.
    for seed in seeds:
        for arm in v.ARMS:
            m.trajectory(out, seed, arm, end, verify_only=True)
    failures = sum(m.f.read(out / k)["row"]["status"] == "failed" for k in raw)
    archive = out / f"return_{stage}.zip"
    sha = digest(archive)
    require(archive.with_suffix(".zip.sha256").read_text().split() == [sha, archive.name], archive)
    needed = raw | {"anchors/a0.json", "anchors/a1.json"}
    needed |= {name[:-5] + ".sha256" for name in needed}
    needed.add("manifest.json")
    for name in ("done.json", "summary.csv", "paired.csv", "by_seed.csv", "steps.csv", "weights.csv", "curves.csv", "moves.csv"):
        needed.add(f"analysis/s{count}_N{end}/{name}")
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        require(len(names) == len(z.namelist()) and needed <= names, "Incomplete or duplicate entries")
        require({k for k in names if k.startswith("raw/") and k.endswith(".json")} == raw, "Archive budget mismatch")
        for name in names:
            path = (out / name).resolve()
            require(path.is_relative_to(out) and path.is_file(), name)
            require(z.read(name) == path.read_bytes(), "Archive differs from disk " + name)
    record = dict(stage=stage, seeds=count, trajectories=count*len(v.ARMS), budget=end,
                  evaluations=cost, failures_charged=failures, anchors=2, sha256=sha)
    print(json.dumps(record))
    return record


def export(out, records):
    dest = ROOT / "results" / "workstation_v15"
    dest.mkdir(parents=True, exist_ok=True)
    paths = [Path("manifest.json")]
    for stage in STAGES:
        paths.extend([Path(f"return_{stage}.zip"), Path(f"return_{stage}.zip.sha256")])
    for folder in ("s3_N24", "s12_N24", "s12_N36", "s12_N48"):
        for name in ("done.json", "summary.csv", "paired.csv", "by_seed.csv", "curves.csv", "moves.csv"):
            paths.append(Path("analysis") / folder / name)
    for p in paths:
        src, target = out / p, dest / p
        require(src.is_file(), src)
        if p.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                if "errors.log" in z.namelist():
                    print("Review embedded errors.log for private paths before public upload:", p)
        require(not target.exists() or digest(target) == digest(src), "Different results already exist " + str(target))
    for p in paths:
        src, target = out / p, dest / p
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            tmp = target.with_suffix(target.suffix + ".part")
            shutil.copyfile(src, tmp)
            require(digest(tmp) == digest(src), "Copy failed " + str(p))
            tmp.replace(target)
    m.f.save(dest / "verified.json", dict(stages=records, solver=SOLVER))
    print("Verified result files copied to", dest, "(no Git operations performed)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["plan", "check", "pilot", "all", "verify"])
    parser.add_argument("--solver", type=Path, default=Path("../aacbo-solver"))
    parser.add_argument("--out", type=Path, default=Path("../aacbo-v15-result"))
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 13))
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export and args.mode not in ("all", "verify"):
        parser.error("--export requires all or verify")
    meta = preflight()
    if args.mode == "plan":
        print("Eligible physical cores:", len(m.physical()))
        return
    out, solver = args.out.resolve(), args.solver.resolve()
    require(not out.is_relative_to(ROOT) and not out.is_relative_to(solver), "Use a separate output directory")
    def invoke(what, stage):
        subprocess.run([sys.executable, "-B", "-u", "full15.py", what, "--stage", stage,
                        "--workers", str(args.workers), "--solver", str(solver), "--out", str(out)], check=True)
    if args.mode != "verify":
        invoke("check", "pilot")
    anchors(out)
    if args.mode == "check":
        return
    records = []
    for stage in STAGES:
        if args.mode != "verify" and not (out / f"return_{stage}.zip.sha256").exists():
            invoke("run", stage)
        records.append(verify(out, stage, meta))
        if args.mode == "pilot":
            return
    if args.export:
        export(out, records)


if __name__ == "__main__":
    main()
