"""Experiment C2p: compile input manifests only. Standard library, no simulation."""
import csv
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parent / "paper_smo_20261217" / "inputs"
OUT = HERE / "inputs"
PROFILES = ("NMC1", "NMC2", "LFP1", "LFP2")
CELLS = {"nmc": (.048, 3.8), "lfp": (.030, 2.6)}
TASKS = {"DEV": (102, 750), "C1": (94, 600), "C2": (104, 600),
         "C3": (104, 900), "C4": (114, 900)}
PILOT = ("AACBO", "Shared", "Residual", "Independent", "HierBO",
         "BO", "MixedBO", "GA", "Random")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    with (P1 / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def geometry(r, task, equal_split=False):
    """All dimensions in SI except route length in km and capacity in kWh."""
    km, h = TASKS[task]
    d, p = r["chem"], r["parallel"]
    v, c, q, f = (r[k] for k in ("speed", "climb1", "climb2", "switch_fraction"))
    two = q is not None
    assert d in CELLS and r["profile"] == d.upper() + ("2" if two else "1")
    assert type(p) is int and p % 5 == 0 and (115 <= p <= 190 if d == "nmc" else 170 <= p <= 285)
    assert 55 <= v <= 74 and 1.8 <= c <= 4 and two == (f is not None)
    if equal_split:
        assert task == "DEV" and two and q == c and f == .5
    elif two:
        assert 1.2 <= q <= 3 and .25 <= f <= .75 and c-q >= .25-1e-12
    phases = [(f*h, c), ((1-f)*h, q)] if two else [(h, c)]
    tc = sum(z/w for z, w in phases)
    xc = sum(z*math.sqrt((v/w)**2-1) for z, w in phases)
    xd = h*math.sqrt((v/1.5)**2-1)
    cruise = km*1000 - 5000 - xc - xd
    mass = 4127.804798157522 + p*120*1.42*CELLS[d][0]
    assert cruise > 0 and mass <= 5670
    check = sum(math.sqrt(v*v-w*w)*z/w for z, w in phases+[(h, 1.5)])
    assert abs(cruise + 5000 + check - km*1000) < 1e-6
    return dict(km=km, height_m=h, cruise_m=round(cruise, 8), climb_s=round(tc, 8),
                effective_mps=round(h/tc, 9), expected_kg=round(mass, 8),
                expected_kWh=round(p*120*3.6*CELLS[d][1]/1000, 8))


def segments(r):
    """Mission inputs only. No RCAIDE imports or model instantiation."""
    h, v = r["height_m"], r["speed"]
    cut = (r["switch_fraction"] or 1.)*h
    legs = [("climb_1", 0., cut, r["climb1"], None)]
    if r["climb2"] is not None:
        legs.append(("climb_2", cut, h, r["climb2"], None))
    legs += [("cruise", h, h, 0., r["cruise_m"]), ("reserve", h, h, 0., 5000.),
             ("descent", h, 0., -1.5, None)]
    x, t = 0., 0.
    rows = []
    for j, (tag, start, end, w, dx) in enumerate(legs):
        dt = (end-start)/w if w else dx/v
        dx = dt*math.sqrt(v*v-w*w)
        assert dt > 0 and dx > 0 and (j == 0 or rows[-1]["end_m"] == start)
        x += dx
        t += dt
        rows.append(dict(uid=r["uid"], leg=j+1, tag=tag, start_m=start, end_m=end,
                         tas_mps=v, vertical_mps=w, dx_m=round(dx, 8), x_end_m=round(x, 8),
                         t_end_s=round(t, 8), initial_soc=1 if j == 0 else None,
                         control_points=r["points"]))
    assert abs(x-r["km"]*1000) < 1e-5
    return rows


def pilot_pool():
    # 3 matched anchor blocks + 29 independently stratified blocks, input only.
    blocks = [(115, 185, 56., 2.1, 1.4, .30), (145, 230, 64.5, 3., 2., .50),
              (175, 280, 73., 3.9, 2.9, .70)]
    rng = random.Random(18124)
    def lhs():
        u = [(i+rng.random())/29 for i in range(29)]
        rng.shuffle(u)
        return u
    for a, b, v, c, q, f in zip(*(lhs() for _ in range(6))):
        c1 = round(1.8+2.2*c, 4)
        blocks.append((115+5*int(a*15), 170+5*int(b*24), round(55+19*v, 4),
                       c1, round(1.2+q*(min(3., c1-.25)-1.2), 4), round(.25+.5*f, 5)))
    out = []
    for i, (nmc, lfp, v, c, q, f) in enumerate(blocks):
        for j, profile in enumerate(PROFILES):
            out.append(dict(id=4*i+j, profile=profile, chem=profile[:3].lower(),
                            parallel=(nmc if j < 2 else lfp), speed=v, climb1=c,
                            climb2=q if j % 2 else None, switch_fraction=f if j % 2 else None))
    return out


def init(pool, seed):
    rng = random.Random(seed)
    groups = []
    for a in PROFILES:
        ids = [r["id"] for r in pool if r["profile"] == a]
        keys = [k for k in ("parallel", "speed", "climb1", "climb2", "switch_fraction")
                if pool[ids[0]][k] is not None]
        spans = {k: max(pool[i][k] for i in ids)-min(pool[i][k] for i in ids) for k in keys}
        def distance(i, j):
            return sum(((pool[i][k]-pool[j][k])/spans[k])**2 for k in keys)
        chosen = [rng.choice(ids)]
        for _ in range(2):
            chosen.append(max(ids, key=lambda i: min(distance(i, j) for j in chosen)))
        groups.append(chosen)
    return [i for row in zip(*groups) for i in rng.sample(row, 4)]


def compile_inputs():
    assert __debug__, "Do not use -O"
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((P1/"manifest.json").read_text())
    for name in ("C_candidates.csv", "jobs.csv", "initial.csv"):
        assert sha(P1/name) == manifest["hashes"][name]
    formal = [dict(id=int(x["id"]), profile=x["profile"], chem=x["chem"],
                   parallel=int(x["parallel"]), **{k: float(x[k]) if x[k] else None
                   for k in ("speed", "climb1", "climb2", "switch_fraction")})
              for x in read("C_candidates.csv")]
    dev = pilot_pool()
    assert len({tuple(r.values())[1:] for r in dev+formal}) == 640
    for pool, n in ((dev, 32), (formal, 128)):
        assert [r["id"] for r in pool] == list(range(n*4))
        assert all(sum(r["profile"] == a for r in pool) == n for a in PROFILES)
    calls = []
    def add(stage, task, row, points, split=False):
        uid = f"{task}-{row['id']:03d}-{'split' if split else 'base'}-{points:02d}"
        if split:
            row = dict(row, profile=row["profile"][:3]+"2", climb2=row["climb1"], switch_fraction=.5)
        calls.append(dict(uid=uid, stage=stage, task=task, points=points, equal_split=int(split),
                          **row, **geometry(row, task, split)))
    for points in (5, 9, 17):
        for row in dev[:12]:
            add("D0a" if points == 5 and 4 <= row["id"] < 8 else "D0b", "DEV", row, points)
        if points != 5:
            for row in dev[:12:2]:
                add("D0b", "DEV", row, points, True)
    for row in dev[12:]:
        add("D1", "DEV", row, 9)
    for task in ("C2", "C3", "C1", "C4"):
        for row in formal:
            add("F", task, row, 9)
    calls.sort(key=lambda r: r["stage"])
    assert len({r["uid"] for r in calls}) == len(calls) == 2212
    assert len([r for r in calls if r["task"] == "DEV" and r["points"] == 9
                and not r["equal_split"]]) == 128
    batches = []
    for (stage, task), group in itertools.groupby(calls, lambda r: (r["stage"], r["task"])):
        group = list(group)
        for start in range(0, len(group), 32):
            chunk = group[start:start+32]
            batch = f"{stage}-{task}-{1+start//32:02d}"
            for r in chunk:
                r["batch"] = batch
            batches.append(dict(batch=batch, calls=len(chunk), max_workers=2,
                                **{f"minutes_at_{t}s": round(math.ceil(len(chunk)/2)*t/60, 2)
                                   for t in (15, 30, 60)}))
    initials = [dict(task="DEV", seed=s, **{f"i{j}": i for j, i in enumerate(init(dev, s), 1)})
                for s in range(8100, 8108)]
    for r in read("initial.csv"):
        if r["group"] == "C":
            initials.append(dict(task="C1-C4", **{k: int(v) for k, v in r.items() if k != "group"}))
    for row in initials:
        pool = dev if row["task"] == "DEV" else formal
        ids = [row[f"i{j}"] for j in range(1, 13)]
        assert len(set(ids)) == 12
        for j in (0, 4, 8):
            assert {pool[i]["profile"] for i in ids[j:j+4]} == set(PROFILES)
    jobs = [dict(task="DEV", seed=s, method=m, initial=12, budget=24)
            for s, m in itertools.product(range(8100, 8108), PILOT)]
    jobs.extend(dict(task="C"+r["task"], seed=int(r["seed"]), method=r["method"],
                     initial=int(r["initial"]), budget=int(r["budget"]))
                for r in read("jobs.csv") if r["group"] == "C")
    assert len(initials) == 40 and len(jobs) == 1736 and sum(r["budget"] for r in jobs) == 81600
    legs = [s for r in calls for s in segments(r)]
    lookup = {r["uid"]: r for r in calls}
    for r in calls:
        if r["equal_split"]:
            base = lookup[r["uid"].replace("-split-", "-base-")]
            assert all(r[k] == base[k] for k in ("cruise_m", "climb_s", "expected_kg", "expected_kWh"))
    files = {"requests.csv": calls, "batches.csv": batches, "initial.csv": initials,
             "replay.csv": jobs, "segments.csv": legs}
    for name, rows in files.items():
        write(name, rows)
    report = dict(status="input_only", simulations_started=0, optimization_runs_started=0,
                  p1_candidates_sha256=sha(P1/"C_candidates.csv"), tasks=TASKS,
                  min_cruise_m={t: min(r["cruise_m"] for r in calls if r["task"] == t) for t in TASKS},
                  counts={s: sum(r["stage"] == s for r in calls) for s in ("D0a", "D0b", "D1", "F")},
                  batches=len(batches), legs=len(legs), replay_jobs=len(jobs),
                  sha256={k: sha(OUT/k) for k in files})
    (OUT/"manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["counts"], report["min_cruise_m"], len(batches))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Input checks require normal Python mode")
    compile_inputs()
