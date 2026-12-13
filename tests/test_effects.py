import unittest
import numpy as np

from aacbo import Effects, Learned
from aacbo.gp import MechanismGP


def model(samples, shares=(0.,1.), residual=.3):
    terms = Effects((.5,-.3),(.8,1.2),shares,residual)
    spec = Learned("f",("x",),(.5,),1.,.2,"effects",effects=terms)
    return MechanismGP(spec,samples).components[0]


class TestEffects(unittest.TestCase):
    def test_shared_slope_and_private_intercept(self):
        # An observation at x=0 only informs the private intercept here.
        zero = model([([0.],"a",8.)],residual=0.)
        q = np.array([[0.],[.7]])
        np.testing.assert_allclose(zero.project(q,"b")[0], [1.5,1.29])
        slope = model([([.7],"a",8.)],residual=0.)
        self.assertGreater(slope.project(q,"b")[0][1],1.29)
        np.testing.assert_allclose(slope.project(q,"b")[0][0],1.5)

    def test_independence_and_identical_within_path_prior(self):
        q = np.array([[0.],[.7]])
        data = [([.3],"a",8.),([.4],"b",-2.)]
        a = model(data,(0.,0.),0.)
        b = model(data[1:],(0.,0.),0.)
        np.testing.assert_allclose(a.project(q,"b")[:2],b.project(q,"b")[:2])
        np.testing.assert_allclose(a.kernel(q,q,True),model([]).kernel(q,q,True))
        np.testing.assert_allclose(a.pair(q,q,"a","b")[-1],0.)

    def test_covariance_and_decomposition(self):
        for rows in ([], [([.2],"a",3.),([.8],"b",2.)]):
            m = model(rows)
            q = np.array([[.2],[.7],[.9]])
            x = m.explain(q,"b")
            reconstructed = sum(v.sum(axis=1) if v.ndim==2 else v for v in x.values())
            np.testing.assert_allclose(reconstructed,m.project(q,"b")[0])
            pts = [(u[None,:],b) for u in q for b in ("a","b","c")]
            cov = np.array([[m.pair(u,v,a,b)[-1][0] for v,b in pts] for u,a in pts])
            self.assertGreater(np.linalg.eigvalsh(cov).min(),-1e-9)
            np.testing.assert_allclose(cov.diagonal(),[m.project(u,b)[1][0]**2 for u,b in pts])
