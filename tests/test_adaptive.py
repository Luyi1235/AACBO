import unittest
from dataclasses import replace

import numpy as np
from scipy.stats import multivariate_normal

from aacbo import EffectFamily, Effects, Learned
from aacbo.gp import MechanismGP


def spec(**kwargs):
    shared = Effects((1., .5), (1., .5), (1., 1.), 1.)
    separate = replace(shared, share=(0., 0.), residual_share=0.)
    f = EffectFamily(("equal","private"), (shared,separate), (.8,.2), **kwargs)
    return Learned("y",("x",),(1.,),0.,.4,"effects",nugget=.1,effects=f)


class AdaptiveTest(unittest.TestCase):
    def test_one_path_provides_no_evidence(self):
        for rows in ([], [([.1],"a",1.),([.25],"a",1.4)]):
            m = MechanismGP(spec(),rows)
            np.testing.assert_allclose(m.weights, [.8,.2])
            self.assertIsNone(m.compare("equal","private")["supported"])

    def test_evidence_against_reference_density(self):
        rows = [([0.],"a",1.),([0.],"b",2.)]
        m = MechanismGP(spec(),rows)
        y = [1.,2.]
        a = multivariate_normal.logpdf(y,[1.,1.],[[1.176,1.16],[1.16,1.176]])
        b = multivariate_normal.logpdf(y,[1.,1.],np.eye(2)*1.176)
        result = m.compare("equal","private")
        self.assertAlmostEqual(result["log_bayes_factor"], a-b)
        self.assertEqual(result["supported"], "private")
        self.assertAlmostEqual(m.weights[0], 1/(1+.25*np.exp(b-a)))
        np.testing.assert_allclose(MechanismGP(spec(update=False),rows).weights,[.8,.2])

    def test_mean_variance_and_paired_scaling(self):
        rows = [([.1],"a",1.),([.4],"b",1.3)]
        m = MechanismGP(spec(spread=.6),rows)
        raw = MechanismGP(spec(),rows)
        q = np.array([[.2],[.7]])
        info = m.explain(q,"b")
        mu, sd = m.predict(q,"b")
        reconstruction = sum(v.sum(axis=1) if v.ndim==2 else v
                             for v in info["contributions"].values())
        np.testing.assert_allclose(reconstruction,mu)
        np.testing.assert_allclose(info["within"]+info["between"],sd**2)
        np.testing.assert_allclose(m.weights,raw.weights)
        for a,b in zip(m.components,raw.components):
            np.testing.assert_allclose(a.pair(q,q,"a","b")[-1],.36*b.pair(q,q,"a","b")[-1])

    def test_reject_unmatched_marginals(self):
        e = spec().effects
        with self.assertRaises(ValueError):
            replace(e,options=(e.options[0],replace(e.options[1],sd=(2.,.5))))
