import unittest

import numpy as np

from aacbo import Graph, Learned, Link, Local, Real, Space


def response(mode=True, cold=False):
    space = Space({b: dict(x=Real(0., 1.)) for b in "abc"})
    links = tuple(Link(a,b,.95,"same conditional response",True) for a,b in ("ab","ac","bc"))
    node = Learned("y", ("x",), (.18,), 1., 3., "local",
                   local=Local((("x","m"),),"N",links,reserve=mode))
    g = Graph(space, {b:[node] for b in space.branches}, "y", {})
    rows = [dict(design=dict(branch=b,x=x), status="complete", values=dict(y=2+x))
            for b in "abc" if b != "a" or not cold
            for x in ((.1,.2) if b == "a" else (.1,.2,.87,.95))]
    return g.fit(rows, 1024, 44)


class Reserve(unittest.TestCase):
    def test_total_transfer_bound_and_variance(self):
        q = np.linspace(0,1,53)[:,None]
        m = response().models["y"].components[0]
        w = m.weights(q,"a")
        private = m.private.project(q,"a")[1]
        np.testing.assert_allclose(sum(w.values()), 1.)
        self.assertTrue(np.all(w["a",]+1e-12 >= (private/3.)**2))
        self.assertTrue(np.all(m.project(q,"a")[1] + 1e-12 >= private**2/3.))
        self.assertLess(w["a",][5], .1)
        self.assertGreater(w["a",][-1], .99)
        self.assertLess(response(False).models["y"].components[0].weights(q,"a")["a",][-1], .1)

    def test_cold_path_and_batch_invariance(self):
        m = response(cold=True).models["y"]
        mu, sd = m.predict(np.array([[.1],[.95]]),"a")
        np.testing.assert_allclose(mu,1.)
        np.testing.assert_allclose(sd,3.)
        q = np.array([[.1],[.46],[.95]])
        for mode in (True,"evidence"):
            p = response(mode).models["y"]
            np.testing.assert_allclose(p.predict(q,"a"),
                                       np.hstack([p.predict(x[None,:],"a") for x in q]))

    def test_joint_covariance_and_contrast(self):
        p = response()
        m = p.models["y"].components[0]
        pts = [(b,np.array([[x]])) for b in "abc" for x in (.12,.43,.95)]
        K = np.array([[m.pair(x,y,a,b)[-1][0] for b,y in pts] for a,x in pts])
        self.assertGreaterEqual(np.linalg.eigvalsh(K).min(), -1e-10)
        delta = p.contrast(dict(branch="a",x=.95),dict(branch="b",x=.95))["y"]
        self.assertAlmostEqual(delta.var(), K[2,2]+K[5,5]-2*K[2,5], delta=.12)
