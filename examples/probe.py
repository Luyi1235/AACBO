"""Controlled decision diagnostic, independent of the aircraft case."""
from dataclasses import replace

from aacbo import Config, Graph, Guard, Known, Learned, Space
from aacbo.search import select


def fixture(offset=.2):
    space = Space({b: {"x": (0., 1., 2., 3., 4.)} for b in ("a", "b")})
    node = Learned("response", ("x",), (1.,), 0., 1., "guarded",
                   guard=Guard((("a","b"),), .45))
    paths = {b: [node, Known("cost", ("response",), lambda y, c=c: y+c)]
             for b, c in (("a", 0.), ("b", offset))}
    graph = Graph(space, paths, "cost", {})
    rows = []
    for b, x, value in [("a", 0., .1), ("b", 0., .1), ("a", 2., -.4), ("b", 4., .1)]:
        design = dict(branch=b, x=x)
        values = dict(response=value)
        rows.append(dict(design=design, values=values, status="complete", feasible=True,
                         objective=graph.observed(design, values)["cost"]))
    return graph, rows


def compare(offset, fantasies=64):
    graph, history = fixture(offset)
    cfg = Config(budget=6, initial=4, draws=128, fantasies=fantasies, shortlist=6, refine=0)
    best = min(r["objective"] for r in history)
    return [select(graph, history, best, replace(cfg, freeze_guard=f)) for f in (True, False)]


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        # -.24 is a post-hoc boundary case for debugging, not performance evidence.
        for offset in (-.6, -.4, -.24, -.2, 0., .2, .4, .6):
            for x, detail in compare(offset):
                p = detail["plan"]
                print(offset, p["freeze_guard"], x, [round(a["total"], 5) for a in p["alternatives"]])
