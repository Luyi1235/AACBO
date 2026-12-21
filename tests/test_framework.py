import tempfile
import unittest
from pathlib import Path

import numpy as np

from aacbo import Config, Graph, Known, Learned, Optimizer, Real, Space
from aacbo.gp import MechanismGP
from aacbo.search import acquisition
from examples.switch import evaluate, problem


class Framework(unittest.TestCase):
    def test_large_discrete_product_keeps_incumbent_without_enumeration(self):
        levels = {f"x{i}": tuple(range(100)) for i in range(5)}
        space = Space({"a": dict(levels, v=Real(0.,1.))})
        best = dict(branch="a", v=.4, **{k: 73 for k in levels})
        points = space.pool(np.random.default_rng(12), 3, set(), limit=7, incumbent=best)
        self.assertEqual(len(points), 21)
        self.assertEqual(sum(all(p[k]==73 for k in levels) for p in points), 3)

    def test_inactive_variable_and_legality(self):
        graph = problem()
        x = dict(branch="direct", speed=.51, size=2)
        other = dict(x, fraction=999)
        self.assertEqual(graph.space.key(x), graph.space.key(other))
        post = graph.fit([], 32, 3)
        sims = post.sample([x, other])
        self.assertNotIn("assist", sims)
        self.assertNotIn("fraction", sims)
        np.testing.assert_array_equal(sims["energy"][0], sims["energy"][1])
        for bad in (dict(x, branch="assisted"), dict(x, speed=2), dict(x, size=2.5),
                    dict(x, branch="assisted", fraction=.7, size=3)):
            with self.assertRaises(ValueError):
                graph.space.canonical(bad)

    def test_reject_cycle_and_inconsistent_inputs(self):
        with self.assertRaises(ValueError):
            Graph(Space({"a": {}}), {"a": [Known("a", ("b",), abs), Known("b", ("a",), abs)]}, "a", {})
        with self.assertRaises(ValueError):
            Graph(Space({"a": {"x": (1,)}, "b": {"y": (1,)}}),
                  {b: [Learned("z", (k,), (1,), 0., 1.)] for b,k in [("a","x"), ("b","y")]}, "z", {})

    def test_shared_draw_and_observed_parents(self):
        graph = problem()
        x = dict(branch="assisted", speed=.39, size=2, fraction=.4)
        row = dict(status="complete", design=x, **evaluate(x, 0))
        post = graph.fit([row], 64, 5)
        samples = post.sample([x])
        np.testing.assert_allclose(samples["limit"]+1.92, samples["load"]-samples["assist"])
        np.testing.assert_allclose(samples["energy"]-samples["loss"]-.08, samples["load"])
        observed = graph.observed(x, row["values"])
        loss = post.models["loss"]
        _, sd = loss.predict(np.array([[observed["net"], 2.]]), "assisted")
        self.assertLess(sd[0], .02)

    def test_sharing_and_negative_transfer(self):
        def model(rho, rows):
            return MechanismGP(Learned("f", ("x",), (1.,), 0., 1., rho=rho), rows)
        x = np.array([[.2]])
        a = [([.2], "a", 1.), ([.8], "a", -1.)]
        for rho in (0., .5, 1.):
            mu, _ = model(rho,a).predict(x, "b")
            self.assertAlmostEqual(mu[0], rho, delta=.03)
        self.assertEqual(model("auto", a+[([.2],"b",1.),([.8],"b",-1.)]).rho, 1.)
        self.assertEqual(model("auto", a+[([.2],"b",-1.),([.8],"b",1.)]).rho, 0.)

    def test_failure_and_no_feasible_incumbent(self):
        graph = problem()
        opt = Optimizer(graph, Config(initial=0, budget=4, pool=3, draws=16), revision="test")
        for status in ("failed", "stopped"):
            req = opt.ask()
            self.assertEqual(req["detail"]["phase"], "feasibility")
            opt.tell(req["id"], status=status, reason="fixture")
        self.assertIsNone(opt.best)
        self.assertEqual(len(opt.history), 2)
        post = graph.fit(opt.history, 32, 3)
        self.assertFalse(any(m.parts for m in post.models.values()))
        x = opt.history[0]["design"]
        a = acquisition(graph, post, [x], opt.history, None)
        b = acquisition(graph, post, [x], [], None)
        self.assertLess(a[0,1], b[0,1])

    def test_restart_pending_duplicate_and_budget(self):
        cfg = Config(budget=8, initial=3, draws=32, pool=4)
        full = Optimizer(problem(), cfg, revision="one")
        full.run(evaluate)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"state.json"
            def restore():
                return Optimizer(problem(), cfg, revision="one", checkpoint=file)
            opt = restore()
            for i in range(8):
                q = opt.ask()
                opt = restore()
                self.assertEqual(q, opt.ask())
                self.assertEqual(q["design"], full.history[i]["design"])
                with self.assertRaises(ValueError):
                    opt.tell(i, values={"load": np.nan})
                opt.tell(i, **evaluate(q["design"], i))
                with self.assertRaises(ValueError):
                    opt.tell(i, **evaluate(q["design"], i))
            self.assertEqual(opt.best["objective"], full.best["objective"])
            with self.assertRaises(StopIteration):
                restore().ask()
            with self.assertRaises(ValueError):
                Optimizer(problem(), cfg, revision="two", checkpoint=file)

    def test_enumeration_exhaustion_and_known_only(self):
        space = Space({"a": dict(x=(1,2,3))}, legal=lambda p: p["x"] != 2)
        graph = Graph(space, {"a": [Known("g", ("x",), lambda x: 2-x)]}, "x", {"g": 1})
        opt = Optimizer(graph, Config(initial=0, budget=5), revision="known")
        best = opt.run(lambda x,i: {"values": {}})
        self.assertEqual(best["objective"], 3)
        self.assertEqual(len(opt.history), 2)
