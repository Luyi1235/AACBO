"""No solver or network access. Run from the repository root."""
import unittest
from math import factorial
import numpy as np
from scipy.integrate import quad
from scipy.special import eval_hermitenorm
from research_v5.value import gain
from research_v5.operator import condition
from .competition import Future, coefficients, bounds, phi, plan, project, future
from .support import make, DIRECTIONS, nominate, scores, compress
from .interval import extreme, enclosure, continuous
from .calibration import guarded
from .screen import shortlist
from .replay import load
from .flight import law, sparse_integral, observe
from .ceiling import perfect
from .physics import reserve


def example():
    return Future(np.ones(1), np.zeros(1), np.array([5.]), np.array([[2.1, 4.8, 3., .5]]),
                  np.array([.8, 1.3, 1., .6]), np.array([1.9, np.inf, -1., 6.]),
                  np.array([[.2, .5], [-.9, .3], [.2, .1], [.1, -.1]]))


class Competition(unittest.TestCase):
    def test_jump_and_tail(self):
        f = example()
        q, a, r = coefficients(f, 6)
        for i in range(4):
            m, s, b, c = f.mu[0, i], f.sd[i], f.b[0], f.cap[i]
            end = (min(c, b)-m)/s
            def integral(h):
                def fun(x):
                    return h(x, np.clip(b-m-x*s, 0., b))*phi(x)
                return quad(fun, -12., end, points=[min(-m/s, end)], epsabs=1e-11)[0]
            for k, pred in enumerate([q]+a):
                exact = integral(lambda x, y:y*eval_hermitenorm(k, x)/np.sqrt(factorial(k)))
                self.assertAlmostEqual(pred[0, i], exact, places=9)
            actual = integral(lambda x, y:y*y)
            self.assertAlmostEqual(actual, r[0, i]+sum(z[0, i]**2 for z in [q]+a), places=9)

    def test_pair_encloses_scalar_integral(self):
        f = example()
        f = f._replace(D=f.D[:, :1], mu=np.array([[1.8, 1.4, 2., 1.98]]))
        def maxval(z):
            return np.max(gain(f.mu+z*f.D[:, 0], np.sqrt(f.sd**2-f.D[:, 0]**2), f.cap, 5.))*phi(z)
        reference = quad(maxval, -9., 9., epsabs=1.e-10, limit=400)[0]
        r = bounds(f)
        self.assertLessEqual(r['lower'], reference+1e-8)
        self.assertLessEqual(reference, r['upper']+1e-8)

    def test_rotation(self):
        f = example()
        b = bounds(f)
        t = f._replace(D=f.D@np.array([[.8, -.6], [.6, .8]]))
        np.testing.assert_allclose(list(bounds(t).values()), list(b.values()), atol=1e-11)

    def test_no_information_and_invalid(self):
        f = example()
        r = bounds(f._replace(D=f.D*0))
        np.testing.assert_allclose(list(r.values()), f.base())
        with self.assertRaises(ValueError):
            bounds(f._replace(D=f.D*100))
        with self.assertRaises(ValueError):
            project(f, np.eye(2), [0., 0.])

    def test_arbitrary_rank(self):
        f = example()
        r = bounds(f._replace(D=np.column_stack([f.D, np.eye(4)*.15])))
        self.assertLessEqual(r['lower'], r['upper'])
        self.assertGreaterEqual(r['lower'], r['base'])

    def test_orthogonal_common_mode(self):
        f = example()
        h = Future(f.w, f.first, np.array([100.]), np.array([[51., 50.]]),
                   np.ones(2), np.full(2, np.inf), np.full((2, 1), .6))
        np.testing.assert_allclose(list(bounds(h).values()), 50., atol=1.e-7)
        self.assertGreater(bounds(h._replace(D=np.array([[.6], [-.6]])))['lower'], 50.)

    def test_sparse_matches_tensor(self):
        for order in (5, 8):
            e, _ = make(314)
            f, _ = future(e, 3, 15)
            self.assertAlmostEqual(sparse_integral(f, order), plan(f, order)[0], places=11)
            self.assertAlmostEqual(sparse_integral(compress(f), order), plan(f, order)[0], places=11)

    def test_projection_is_physical(self):
        e, _ = make(817)
        f, L = future(e, 2, 20)
        g = project(f, L, DIRECTIONS)
        I = e.indices(2, 2)
        V = e.cov-np.outer(e.cov[:, 2], e.cov[2])/e.cov[2, 2]
        for direction, row in zip(DIRECTIONS, g):
            h = np.zeros(len(V))
            h[I[1:]] = direction
            t = V@h/np.sqrt(h@V@h)
            np.testing.assert_allclose(row, np.delete(t[:e.n], 2), atol=1e-12)

    def test_ties_and_filter(self):
        self.assertEqual(shortlist([dict(lower=2., upper=3.), dict(lower=1., upper=2.),
                                    dict(lower=0., upper=1.5)]), [0, 1])
        e, _ = make(25, 'null')
        t = [scores(e, x, 14, 7) for x in range(e.n)]
        mv, cut = nominate(t)
        self.assertEqual(mv['Joint'], mv['Ordinary'])
        self.assertFalse(cut[mv['Joint']])


class Calibration(unittest.TestCase):
    def test_all_not_average(self):
        Q = np.array([[[.2, .5]], [[.2, .1]]])
        self.assertEqual(guarded(Q, np.array([0]))[0], 0)

    def test_sd_bounds(self):
        rng = np.random.default_rng(701)
        b = rng.uniform(0., 6., 200)
        c = rng.uniform(-1., 8., 200)
        m = rng.uniform(-3., 6., 200)
        for s in np.linspace(.1, 2., 21):
            val = gain(m, s, c, b)
            self.assertTrue(np.all(val >= extreme(m, .1, 2., c, b, False)-1e-10))
            self.assertTrue(np.all(val <= extreme(m, .1, 2., c, b, True)+1e-10))

    def test_arc(self):
        rng = np.random.default_rng(751)
        L = np.array([[.9, 0.], [-.2, .6]])
        for radius in (.001, .03, .25):
            m = rng.normal(4., .5, 60)
            cap = rng.normal(4., .5, 60)
            b = np.full(60, 5.)
            T = rng.normal(2.5, .6, (2, 60))
            y = rng.normal(3., 1., 60)
            a = rng.normal(0., .5, (60, 2))
            v = np.sum(a*a, axis=1)+.3
            lo, hi = enclosure(m, v, a@L.T, cap, b, T, L, y, .3, radius)
            for theta in np.linspace(.3-radius, .3+radius, 101):
                w = np.array([np.cos(theta), np.sin(theta)])
                s = np.linalg.norm(w@L)
                d = a@L.T@w/s
                val = gain(m+d*(y-w@T)/s, np.sqrt(v-d*d), cap, b)
                self.assertTrue(np.all((lo <= val+1e-10) & (hi >= val-1e-10)))

    def test_unresolved_reverts(self):
        p = np.array([0])
        selected = continuous(p, np.array([1]), np.ones((1, 2)), np.ones(2),
                              np.zeros((2, 2)), np.ones(2), np.array([2.]),
                              np.zeros((2, 1)), np.eye(2), np.ones(1), .1, depth=1)
        np.testing.assert_array_equal(selected, p)


class Flight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hist, cls.group = load(713000, None)
        cls.points = [d['row']['design'] for _, d in cls.group[:8]]
        cls.e, cls.meta = law(cls.hist, cls.points)

    def test_step_and_covariance(self):
        e, meta = law(self.hist, self.points, step=.0005)
        np.testing.assert_allclose(e.mean, self.e.mean, rtol=.0001, atol=.001)
        np.testing.assert_allclose(e.cov, self.e.cov, rtol=.001, atol=.003)
        np.linalg.cholesky(e.cov)

    def test_prospective_only(self):
        e = self.e
        p = perfect(e, self.meta)
        np.testing.assert_array_equal(e.mean, p.mean)
        np.testing.assert_array_equal(e.cov[:2*e.n], p.cov[:2*e.n])
        self.assertTrue(np.all(p.cov.diagonal()[2*e.n:] < e.cov.diagonal()[2*e.n:]))
        np.linalg.cholesky(p.cov)
        f, _ = future(e, 0, 15, 5)
        self.assertAlmostEqual(sparse_integral(f, 5), plan(f, 5)[0], places=11)

    def test_one_paid_report(self):
        e = self.e
        z = observe(self.group[0][1], 0, self.meta)
        mean, cov = condition(e, 0, z)
        self.assertAlmostEqual(mean[0], z[0])
        self.assertAlmostEqual(cov[0, 0], 0.)
        self.assertTrue(np.all(np.diag(cov)[1:] > 0))
        self.assertLess(max(abs(reserve(r)[1]) for r in self.hist), .0001)

    def test_heterogeneous_variance(self):
        from .flight import variance_components
        s = np.linspace(.3, 2., 25)
        v = variance_components(1./s[:12], np.eye(12)*.01, s)
        self.assertTrue(np.all(np.isfinite(v)) and np.all(v > 0))
        self.assertGreater(v[0], v[-1])

    def test_cascade_and_dense(self):
        from .screen import cascade
        e = self.e
        x, _, _ = cascade(e, k=20, l=7, order=9)
        reference = [plan(future(e, i, 20, 7)[0], 9)[0] for i in range(e.n)]
        self.assertEqual(x, int(np.argmax(reference)))

    def test_frozen_design_inputs(self):
        # Adding unrelated candidates must not change the history-only scale fit.
        a, _ = law(self.hist, self.points[:4], refit=True)
        b, _ = law(self.hist, self.points, refit=True)
        keep = np.arange(len(b.mean)) % b.n < a.n
        np.testing.assert_allclose(a.mean, b.mean[keep], atol=1e-6)
        np.testing.assert_allclose(a.cov, b.cov[np.ix_(keep, keep)], atol=1e-6)
