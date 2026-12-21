"""Audit the paired histories and stress a knowingly misspecified prior."""
import json
import numpy as np
from threadpoolctl import threadpool_limits

from aacbo import Graph, Learned, Link, Local, Real, Space
from examples.layer2 import OUT, POLICIES, SEEDS, BUDGET, save


def stress(bandwidth, adaptive, trusted):
    space = Space({b: dict(x=Real(0., 1.)) for b in "abc"})
    links = tuple(Link(a, b, .95, "Stress test: assumed common response", trusted)
                  for a,b in ("ab", "ac", "bc"))
    policy = Local((("x", "1"),), "1", links, bandwidth, adaptive)
    node = Learned("y", ("x",), (.18,), 0., 1., "local", local=policy)
    graph = Graph(space, {b: [node] for b in space.branches}, "y", {})

    def truth(b, x):
        return np.where((b == "b") & (x > .5), -1., 1.)*(1+.4*np.sin(8*x))

    train = []
    for b, xs in zip("abc", [(.04,.23,.72,.94), (.05,.15,.25,.70,.81,.96), (.03,.13,.24,.73,.82,.93)]):
        for x in xs:
            train.append(dict(status="complete", design=dict(branch=b, x=x), values=dict(y=truth(b, x))))
    model = graph.fit(train, 64, 5).models["y"]
    result = {}
    for region, x in [("agree", np.linspace(.06,.22,41)), ("conflict", np.linspace(.74,.92,41))]:
        w = model.components[0].weights(x[:, None], "a")
        mean, sd = model.predict(x[:, None], "a")
        error = np.abs(mean-truth("a", x))
        result[region] = dict(mae=float(error.mean()), coverage90=float((error <= 1.644854*sd).mean()),
                              weights={"".join(k): float(v.mean()) for k,v in w.items()})
    return result


def aggregate():
    runs = {name: [] for name in POLICIES}
    for km in (95,102,105):
        data = json.loads((OUT/f"replay{km}.json").read_text())
        for name, rows in data.items():
            assert [r["seed"] for r in rows] == list(SEEDS)
            for r, ref in zip(rows, data["physical"]):
                history = r["history"]
                assert len(history) == BUDGET
                assert all(a["design"] == b["design"] for a,b in zip(history[:4],ref["history"][:4]))
                assert all("plan" not in a["detail"] for a in history)
            runs[name].extend(rows)
    result = {}
    for name, rows in runs.items():
        delta = np.array([a["capped"]-b["capped"] for a,b in zip(runs["physical"], rows)])
        result[name] = dict(capped=float(np.mean([r["capped"] for r in rows])),
                            hits=sum(r["hit"] is not None for r in rows),
                            physical_win_tie_loss=[int((np.sign(delta)==s).sum()) for s in (-1,0,1)],
                            changed_trajectories=sum(any(i["design"] != j["design"]
                                for i,j in zip(a["history"], b["history"])) for a,b in zip(runs["physical"], rows)))
    return result


if __name__ == "__main__":
    with threadpool_limits(1):
        results = dict(aggregate=aggregate(), stress={
            label: {h: stress(h, adaptive, trusted) for h in (.5, 1., 2.)}
            for label, adaptive, trusted in [("private",False,False), ("prior_only",False,True),
                                            ("physical",True,True), ("local",True,False)]})
        save("audit.json", results)
        print(results["aggregate"])
        print({k:v[1.] for k,v in results["stress"].items()})
