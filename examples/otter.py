"""Small continuous-space integration check with the existing RCAIDE evaluator."""
import json
from math import sqrt
from pathlib import Path
import sys

from aacbo import Config, Graph, Guard, Known, Learned, Link, Local, Optimizer, Real, Space

ROOT = Path(__file__).resolve().parents[1]
KM = 102
CELLS = {"nmc": (.048, 3.8), "lfp": (.030, 2.6)}


def problem(sharing="average", *, grid=False, bandwidth=1., mission=KM, domain=None):
    if mission not in (95, 102, 105) or (mission != KM and not grid):
        raise ValueError("Non-default missions require an archived grid")
    speed = (57., 62., 67.) if grid else Real(57., 70.)
    climb = (2., 3.) if grid else Real(2., 3.)
    packs = (("nmc", (125, 140, 160, 180)), ("lfp", (180, 200, 225, 245)))
    if mission != KM:
        speed = (56., 61., 66.)
        packs = (("nmc", (125, 145, 165, 185)), ("lfp", (180, 200, 220, 240)))
    if domain is not None:
        packs, speed, climb = domain
    space = Space({b: dict(parallel=levels, speed=speed, climb=climb) for b, levels in packs})
    air = (("mass", "kg"), ("speed", "m/s"), ("climb", "m/s"))
    interfaces = {
        "terminal": (air, "kWh", .8, "Same airframe and mission given pack mass; electrical load may differ"),
        "throttle_excess": (air, "1", .8, "Common propulsors; voltage and current limits may differ"),
        "gap": ((("terminal", "kWh"), ("capacity", "kWh")), "kWh", .2,
                "Cell losses depend on chemistry and unobserved power history"),
        "soc_delta": ((("energy", "kWh"), ("capacity", "kWh")), "1", .5,
                      "Common energy accounting with chemistry-dependent SOC correction"),
    }
    def policy(name, tolerance=None):
        if sharing == "private":
            return dict(rho=0.)
        if sharing in ("local", "physical", "unprotected", "prior_only", "reserve", "reserve_fixed", "evidence") or (sharing == "local_tail" and tolerance is not None):
            inputs, unit, prior, reason = interfaces[name]
            trusted = sharing != "local" and tolerance is None
            link = Link("nmc", "lfp", .95 if trusted else prior, reason, trusted=trusted)
            return dict(rho="local", local=Local(inputs, unit, (link,), bandwidth,
                                                adaptive=sharing not in ("prior_only", "reserve_fixed"),
                                                protect=sharing != "unprotected",
                                                reserve="evidence" if sharing == "evidence" else
                                                sharing in ("reserve", "reserve_fixed")))
        if tolerance is None:
            return dict(rho=1.)
        if sharing == "guarded":
            return dict(rho=sharing, guard=Guard((("nmc","lfp"),), tolerance))
        return dict(rho=sharing)
    paths = {}
    for b, (kg, ah) in CELLS.items():
        paths[b] = [
            Known("mass", ("parallel",), lambda p, kg=kg: p*120*1.42*kg),
            Known("capacity", ("parallel",), lambda p, ah=ah: p*120*3.6*ah/1000),
            Learned("terminal", ("mass", "speed", "climb"), (400., 12., 2.), 80., 8., **policy("terminal")),
            Learned("gap", ("terminal", "capacity"), (12., 80.), .8, .8, **policy("gap", .25)),
            Known("energy", ("terminal", "gap"), lambda t, d: t+d),
            Learned("soc_delta", ("energy", "capacity"), (12., 80.), 0., .01, **policy("soc_delta", .003)),
            Known("reserve", ("energy", "capacity", "soc_delta"), lambda e, c, r: e/c-.35-r),
            Learned("throttle_excess", ("mass", "speed", "climb"), (400., 12., 2.), -.2, .12,
                    **policy("throttle_excess")),
            Known("overweight", ("mass",), lambda m: m+4127.804798157522-5670.),
        ]
    return Graph(space, paths, "energy", {"reserve": .05, "throttle_excess": .1, "overweight": 100.})


def parameters(x, km=KM):
    v, h, b = x["speed"], x["climb"], x["branch"]
    distance = km*1000-5000-sum(600/r*sqrt(v*v-r*r) for r in (h, 1.5))
    return dict(plane=b, parallel=x["parallel"], speed=v, climb=h, distance=distance,
                points=5, cell_Ah=CELLS[b][1])


def adapt(row, km=KM):
    from experiments.campaign import checks
    flags = checks(row, km)
    if set(flags)-{"reserve", "mtow", "throttle"}:
        return dict(status="failed", reason=",".join(flags))
    t, e, c = (row[k]/1000 for k in ("terminal_Wh", "depletion_Wh", "nominal_Wh"))
    u = [v for seg in row["segments"].values() for v in seg["throttle"]]
    return dict(values=dict(terminal=t, gap=e-t, soc_delta=row["min_soc"]-1+e/c,
                            throttle_excess=max(max(u)-1, -min(u))))


def smoke(out):
    sys.path.insert(0, str(ROOT/"experiments"))
    from electric import record
    graph = problem()
    opt = Optimizer(graph, Config(budget=7, initial=4, draws=64, pool=6, refine=1),
                    revision="otter-102-v2", checkpoint=out/"optimizer.json")

    def evaluate(x, i):
        path = out/f"{i:03}.jsonl"
        d = parameters(x)
        row = json.loads(path.read_text()) if path.exists() else record(path, **d)
        if row["design"] != d:
            raise ValueError("Mismatched evaluation cache")
        result = adapt(row)
        if "values" in result:
            obs = graph.observed(x, result["values"])
            for a, b in ((obs["mass"], row["battery_kg"]), (obs["capacity"], row["nominal_Wh"]/1000),
                         (obs["energy"], row["depletion_Wh"]/1000), (obs["reserve"], .65-row["min_soc"]),
                         (obs["overweight"], row["zfw"]-row["mtow"])):
                if abs(a-b) > 1e-7:
                    raise ValueError(f"Physics interface mismatch: {a}, {b}")
        return result

    return opt.run(evaluate)


if __name__ == "__main__":
    print(smoke(ROOT/"results/framework_v02/otter"))
