import unittest
import numpy as np

from examples.otter import problem
from examples.trend_otter import trend_graph
from examples.residual_otter import residual_graph


class TestResidual(unittest.TestCase):
    def setUp(self):
        self.base = trend_graph(problem(grid=True),102,basis="free")

    def test_shared_trend_independent_residual(self):
        g = residual_graph(self.base,structure="fallback")
        model = g.fit([],128,1).models["terminal"]
        x = np.array([[.1,.2,0.,.03]])
        shared,_,partial,private = [c.pair(x,x,"nmc","lfp") for c in model.components]
        np.testing.assert_allclose(shared[1],partial[1])
        np.testing.assert_allclose(shared[-1]-partial[-1],model.spec.sd**2)
        self.assertGreater(partial[-1][0],private[-1][0])
        self.assertAlmostEqual(private[-1][0],0.)

    def test_calibration_does_not_change_measurement_noise_or_bias(self):
        g = residual_graph(self.base,structure="original",scale=.015)
        a,b = self.base.specs["terminal"],g.specs["terminal"]
        self.assertEqual(a.effects,b.effects)
        self.assertAlmostEqual(a.sd**2*a.nugget,b.sd**2*b.nugget)
        self.assertAlmostEqual(b.sd/a.sd,1.5)
        for name in ("gap","throttle_excess","soc_delta"):
            self.assertEqual(g.specs[name],self.base.specs[name])
