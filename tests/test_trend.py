import unittest

import numpy as np

from examples.otter import problem
from examples.trend_otter import trend_graph


class TestTrend(unittest.TestCase):
    def setUp(self):
        self.base = problem("private", grid=True)
        self.graph = trend_graph(self.base, 102)
        self.point = dict(branch="nmc",parallel=140,speed=62.,climb=2.)
        self.y = dict(terminal=76.,gap=.8,soc_delta=.0003,throttle_excess=-.2)

    def test_known_accounting_and_physical_features(self):
        def observed(p):
            result = self.graph.observed(p,self.y)
            baseline = self.base.observed(p,self.y)
            for key in [self.base.objective,*self.base.constraints]:
                self.assertEqual(result[key],baseline[key])
            return result

        a = observed(self.point)
        b = observed(dict(self.point,speed=67.))
        c = observed(dict(self.point,speed=57.))
        self.assertAlmostEqual(b["curvature"],c["curvature"])
        self.assertAlmostEqual(b["interaction"],-c["interaction"])
        self.assertGreater(b["stress"],a["stress"])
        self.assertGreater(observed(dict(self.point,parallel=180))["load"],a["load"])

    def test_no_transfer_from_other_branch_in_private_control(self):
        g = trend_graph(self.base,102,"private")
        row = dict(design=dict(self.point,branch="lfp",parallel=200),
                   status="complete",values=self.y)
        a,b = (g.fit(history,128,45).sample([self.point]) for history in ([],[row]))
        for key in ["energy",*g.constraints]:
            np.testing.assert_allclose(a[key],b[key])

    def test_evidence_and_physical_contributions(self):
        row = dict(design=self.point,status="complete",values=self.y)
        m = self.graph.fit([row],128,12).models["terminal"]
        np.testing.assert_allclose(m.weights, [1/3]*3)
        obs = self.graph.observed(self.point,self.y)
        q = np.array([[obs[k] for k in m.spec.parents]])
        info = m.explain(q,"nmc")
        self.assertEqual(info["contributions"]["prior"][0],0.)
        mu,sd = m.predict(q,"nmc")
        np.testing.assert_allclose(mu,sum(np.sum(v) for v in info["contributions"].values()))
        np.testing.assert_allclose(sd**2,info["within"]+info["between"])

    def test_drag_coordinates_and_interface(self):
        g = trend_graph(self.base,102,basis="corrected")
        a,b = [g.observed(dict(self.point,speed=v),self.y) for v in (57.,67.)]
        self.assertAlmostEqual(a["dynamic"]*a["induced"],b["dynamic"]*b["induced"])
        self.assertGreater(b["dynamic"],a["dynamic"])
        self.assertLess(b["induced"],a["induced"])
        heavy = g.observed(dict(self.point,speed=57.,parallel=180),self.y)
        self.assertGreater(heavy["induced"],a["induced"])
        self.assertEqual(heavy["dynamic"],a["dynamic"])
        baseline = self.graph.observed(dict(self.point,speed=57.),self.y)
        for key in (g.objective,*g.constraints):
            self.assertEqual(a[key],baseline[key])
        for key in g.specs.keys()-{"terminal"}:
            self.assertEqual(g.specs[key],self.graph.specs[key])

    def test_drag_prior_and_offset_budget(self):
        g = trend_graph(self.base,102,basis="corrected")
        spec = g.specs["terminal"]
        shared,offset,private = spec.effects.options
        self.assertEqual(shared.mean,(0.,)*5)
        self.assertEqual(len(set(shared.sd[1:])),1)
        self.assertAlmostEqual(offset.sd[0]**2,spec.sd**2*spec.nugget)
        self.assertEqual(offset.share,(0.,1.,1.,1.,1.))
        self.assertEqual(private.share,(0.,)*5)
        point = self.point
        q = g.observed(point,self.y)
        x = np.array([[q[k] for k in spec.parents]])
        post = g.fit([],128,42).models["terminal"]
        pairs = [component.pair(x,x,"nmc","lfp") for component in post.components]
        for pair in pairs[1:]:
            np.testing.assert_allclose(pair[1],pairs[0][1])
        np.testing.assert_allclose(pairs[0][-1]-pairs[1][-1],offset.sd[0]**2)
        self.assertEqual(pairs[2][-1][0],0.)

    def test_free_drag_reuses_v09_prior_and_centers_at_reference(self):
        g = trend_graph(self.base,102,basis="free")
        spec = g.specs["terminal"]
        old = self.graph.specs["terminal"]
        self.assertEqual(spec.effects.prior,old.effects.prior)
        for a,b in zip(spec.effects.options,old.effects.options):
            self.assertEqual(a.sd,b.sd[:-1])
            self.assertEqual(a.share,b.share[:-1])
            self.assertFalse(any(a.mean))
        q = g.observed(self.point,self.y)
        self.assertAlmostEqual(q["dynamic"],0.)
        self.assertAlmostEqual(q["induced"],q["load"])
        with self.assertRaises(ValueError):
            trend_graph(self.base,102,"linear",basis="free")
