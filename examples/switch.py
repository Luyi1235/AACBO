"""Small deterministic software fixture, not an aircraft performance model."""
from pathlib import Path
from aacbo import Config, Graph, Known, Learned, Optimizer, Real, Space


def problem(sharing="average"):
    common = dict(speed=Real(.1, 1.), size=(1, 2, 3))
    space = Space({"direct": common, "assisted": dict(common, fraction=Real(.1, .75))},
                  legal=lambda x: x["size"] + x.get("fraction", 0) <= 3.5)
    load = Learned("load", ("speed", "size"), (.5, 2.), 2., 1., rho=1.)
    assist = Learned("assist", ("load", "fraction"), (1., .4), .6, .5)
    loss = Learned("loss", ("net", "size"), (1., 2.), .3, .3, rho=sharing)
    tail = [loss, Known("energy", ("load", "loss", "cost"), lambda a,b,c: a+b+c),
            Known("limit", ("net", "size"), lambda p,s: p-.96*s),
            Known("minimum_speed", ("speed",), lambda v: .36-v)]
    paths = {
        "direct": [load, Known("net", ("load",), lambda a: a), Known("cost", (), lambda: 0.), *tail],
        "assisted": [load, assist, Known("net", ("load", "assist"), lambda a,b: a-b),
                     Known("cost", ("fraction",), lambda f: .20*f), *tail],
    }
    return Graph(space, paths, "energy", {"limit": 1., "minimum_speed": .2})


def evaluate(x, call_id):
    v, size = x["speed"], x["size"]
    if v > .94 and size == 1:
        return dict(status="failed", reason="fixture: no solver convergence")
    load = 1.2 + .12*size + 4*(v-.55)**2
    values = dict(load=load)
    if x["branch"] == "assisted":
        values["assist"] = load*x["fraction"]*.85
    net = load-values.get("assist", 0)
    values["loss"] = .25*net**2/size + (.03 if "assist" in values else 0)
    return dict(values=values)


if __name__ == "__main__":
    run = Optimizer(problem(), Config(budget=14, initial=5, draws=64, pool=8), revision="switch-2",
                    checkpoint=Path("results/framework_v02/switch.json"))
    print(run.run(evaluate))
