import unittest
import numpy as np
from aacbo import Config, Graph, Learned, Optimizer, Real, Space
from examples.switch import problem


def simple(rho):
    space = Space({b: {"x": Real(0, 1)} for b in ("a", "b")})
    node = Learned("y", ("x",), (1.,), 0., 1., rho)
    return Graph(space, {b: [node] for b in space.branches}, "y", {})


def measure(branch, x, y):
    return dict(status="complete", design=dict(branch=branch, x=x), values=dict(y=y))


class Sharing(unittest.TestCase):
    def test_pair_covariance_prior_and_conditioning(self):
        a, b = dict(branch="a", x=.5), dict(branch="b", x=.5)
        for rho in (0., .5, 1.):
            g = simple(rho)
            p = g.fit([], 4096, 19)
            self.assertAlmostEqual(p.contrast(a, b)["y"].var(), 2*(1-rho), delta=.012)
            self.assertTrue((p.contrast(a, a)["y"] == 0).all())
            p = g.fit([measure("a", .5, 2.)], 4096, 3)
            delta = p.contrast(a, b)["y"]
            # Condition the linear contrast y_b-y_a on a noisy observation of y_a.
            self.assertAlmostEqual(delta.mean(), 2*(rho-1)/1.0025, delta=.005)
            self.assertAlmostEqual(delta.var(), 2*(1-rho)-(rho-1)**2/1.0025, delta=.012)

    def test_averaging_respects_lack_of_evidence_and_conflicting_observations(self):
        g = simple("average")
        train = [measure("a", .2, 2.), measure("a", .8, -2.)]
        p = g.fit(train, 4096, 1)
        model = p.models["y"]
        np.testing.assert_allclose(model.weights, .2)
        mean, sd = model.predict(np.array([[.2]]), "b")
        samples = p.sample([dict(branch="b", x=.2)])["y"]
        self.assertAlmostEqual(mean[0], samples.mean(), delta=.015)
        self.assertAlmostEqual(sd[0], samples.std(), delta=.015)
        self.assertGreater(sd[0], 1.)
        consistent = train + [measure("b", .2, 2.), measure("b", .8, -2.)]
        opposing = train + [measure("b", .2, -2.), measure("b", .8, 2.)]
        self.assertGreater(g.fit(consistent, 64, 1).models["y"].rho, .90)
        self.assertLess(g.fit(opposing, 64, 1).models["y"].rho, .10)

    def test_only_design_roots_can_be_changed(self):
        p = problem().fit([], 128, 9)
        x = dict(branch="direct", speed=.4, size=2)
        y = dict(x, branch="assisted", fraction=.35)
        delta = p.contrast(x, y)
        self.assertTrue((delta["minimum_speed"] == 0).all())
        self.assertGreater(delta["energy"].std(), 0.)
        with self.assertRaises(ValueError):
            p.contrast(x, dict(y, load=123.))

    def test_candidate_cap_including_refinement_and_branch_coverage(self):
        space = Space({str(i): dict(x=Real(0., 1.), level=tuple(range(100))) for i in range(12)})
        node = Learned("objective", ("x","level"), (.3,30.), 0., 1., "average")
        g = Graph(space, {b: [node] for b in space.branches}, "objective", {})
        opt = Optimizer(g, Config(budget=15, initial=12, candidates=9, refine=3, draws=16), revision="cap")
        opt.run(lambda x, i: dict(values={"objective": x["x"]}))
        self.assertEqual(len({r["design"]["branch"] for r in opt.history[:12]}), 12)
        self.assertLessEqual(max(r["detail"]["candidates"] for r in opt.history), 9)
