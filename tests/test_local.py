import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from aacbo import Config, Graph, Known, Learned, Link, Local, Optimizer, Real, Space
from examples.otter import problem


def fixture(trusted=False, triangle=False):
    space = Space({b: dict(x=Real(0., 1.)) for b in "abc"})
    pairs = ["ab", "ac"] + (["bc"] if triangle else [])
    links = tuple(Link(a, b, .8, "Common response at equal load", trusted) for a, b in pairs)
    node = Learned("y", ("load",), (.2,), 0., 1., "local",
                   local=Local((("load", "N"),), "W", links))
    paths = {b: [Known("load", ("x",), lambda x: x), node] for b in space.branches}
    return Graph(space, paths, "y", {})


def row(b, x, y):
    return dict(status="complete", design=dict(branch=b, x=x), values=dict(y=y))


def model(graph, rows):
    return graph.fit(rows, 32, 2).models["y"].components[0]


class LocalSharing(unittest.TestCase):
    def test_conflict_weakens_extrapolation_without_erasing_supported_region(self):
        rows = [row(b, x, 1+x if b == "a" or x < .5 else -1-x)
                for b in "ab" for x in (.05, .16, .8, .95)]
        m = model(fixture(True), rows)
        w = m.weights(np.array([[.1], [.5], [.9]]), "a")["a", "b"]
        self.assertGreater(w[0], .5)
        self.assertLess(max(w[1:]), 1e-8)

    def test_local_reversal_and_fallback(self):
        g = fixture()
        rows = [row(b, x, 1+x) for b in "ab" for x in (.05, .16, .8, .95)]
        before = model(g, rows)
        q = np.array([[.1], [.5], [.9]])
        self.assertGreater(before.weights(q, "a")["a", "b"][2], .5)
        rows += [row("b", .9, -2.)]
        after = model(g, rows)
        w = after.weights(q, "a")["a", "b"]
        self.assertGreater(w[0], .5)
        np.testing.assert_array_equal(w[1:], 0.)
        for actual, private in zip(after.project(q, "a")[:2], after.private.project(q, "a")[:2]):
            np.testing.assert_allclose(actual[1:], private[1:])

    def test_no_data_duplicates_and_negative_evidence_against_trusted_link(self):
        g = fixture()
        rows = [row("a", .2, 1.), row("a", .3, 1.)]
        q = np.array([[.2]])
        self.assertEqual(model(g, rows).project(q, "b")[1][0], 1.)
        rows += [row("b", .2, -1.)]*3
        self.assertFalse(model(g, rows).edges)
        self.assertLess(model(fixture(True), rows).weights(q, "a")["a", "b"][0], 1e-8)
        self.assertFalse(model(fixture(True), []).edges)

    def test_unauthorized_indirect_path_is_private(self):
        g = fixture()
        rows = [row(b, x, 1+x) for b in "abc" for x in (.1, .18)]
        q = np.array([[.13]])
        m = model(g, rows)
        self.assertEqual(m.pair(q, q, "b", "c")[-1][0], 0.)
        self.assertEqual(len(m.weights(q, "a")), 3)
        changed = model(g, rows+[row("c", .13, -4.)])
        np.testing.assert_allclose(m.project(q, "b")[:2], changed.project(q, "b")[:2])

    def test_joint_psd_and_correlated_contrast(self):
        g = fixture(triangle=True)
        rows = [row(b, x, 1+x+i*.015) for i,b in enumerate("abc") for x in (.1,.18,.7,.85)]
        m = model(g, rows)
        pts = [(b, np.array([[x]])) for b in "abc" for x in (.11,.14,.3,.6,.8)]
        cov = np.array([[m.pair(x,y,a,b)[-1][0] for b,y in pts] for a,x in pts])
        np.testing.assert_allclose(cov, cov.T, atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(), -1e-10)
        self.assertGreater(cov[0,5], 0.)
        np.testing.assert_allclose(cov.diagonal(), [m.project(x,b)[1][0]**2 for b,x in pts])
        p = g.fit(rows, 4096, 42)
        a, b = dict(branch="a", x=.11), dict(branch="b", x=.11)
        self.assertTrue((p.contrast(a,a)["y"] == 0).all())
        expected = cov[0,0]+cov[5,5]-2*cov[0,5]
        self.assertAlmostEqual(p.contrast(a,b)["y"].var(), expected, delta=.01*expected)

    def test_physical_interface(self):
        ab = Link("a","b",.5,"same unit")
        with self.assertRaises(ValueError):
            Local((("x","N"),),"W",(ab, Link("b","a",.8,"duplicate")))
        with self.assertRaises(ValueError):
            Learned("y", ("load",), (1.,), 0., 1., "local", local=Local((("x","N"),),"W",(ab,)))
        with self.assertRaises(ValueError):
            Graph(Space({"a": dict(load=(1,2))}), {"a":[fixture().specs["y"]]}, "y", {})
        z = Learned("z", ("y",), (1.,), 0., 1., "local", local=Local((("y","kW"),),"J",(ab,)))
        g = fixture()
        with self.assertRaises(ValueError):
            Graph(g.space, {k: v+[z] for k,v in g.paths.items()}, "z", {})

    def test_resume_and_policy_signature(self):
        cfg = Config(initial=2, budget=4, draws=16, refine=0)
        with TemporaryDirectory() as tmp:
            def resume(mode="physical"):
                return Optimizer(problem(mode, grid=True), cfg, revision="test", checkpoint=Path(tmp)/"run.json")
            opt = resume()
            for i in range(2):
                opt.ask()
                opt.tell(i, values=dict(terminal=80., gap=1., soc_delta=0., throttle_excess=-.2))
            request = opt.ask()
            self.assertEqual(resume().ask(), request)
            for terms in request["detail"]["local_weights"].values():
                self.assertAlmostEqual(sum(t["weight"] for t in terms), 1.)
            with self.assertRaises(ValueError):
                resume("local")
        with self.assertRaises(ValueError):
            Optimizer(fixture(), Config(fantasies=2), revision="unsupported")
