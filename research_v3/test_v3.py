"""Offline tests. Only the BoTorch test requires optional dependencies."""
from pathlib import Path
import tempfile
from unittest import TestCase, skipUnless
import importlib.util
import math
import numpy as np
from scipy.special import ndtri, ndtr

from research_v2.flight import initial, save
from research_v2.pools import archive
from research_v2.policy import prepare
from . import conditional
from .audit import paired
from .external import encode
from .study import check_prefix, SEEDS, METHODS


class Policy(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.pool=archive(714000)

    def test_censored_normal(self):
        z=ndtri((np.arange(16384)+.5)/16384)
        mu=np.array([[1.],[5.],[.2]])
        sd=np.array([[.5],[2.],[0.]])
        t=1.5
        x,p=conditional.restrict(mu,sd,z,t)
        self.assertTrue((x<=t).all())
        q=(t-mu[:2])/sd[:2]
        expected=(t-mu[:2])*ndtr(q)+sd[:2]*np.exp(-q**2/2)/np.sqrt(2*np.pi)
        np.testing.assert_allclose((t-x[:2]).mean(axis=1)*p[:2,0],expected[:,0],atol=1.e-5)
        self.assertEqual(p[2,0],1.)
        self.assertEqual(conditional.cdf(0.,mu,sd)[2,0],0.)

    def test_intercept_only(self):
        g,h,_=prepare('S1',self.rows)
        a=conditional.flat(g)
        e=a.specs['terminal'].effects.options[0]
        self.assertGreater(e.sd[0],0.)
        self.assertEqual(sum(e.sd[1:]),0.)
        self.assertEqual(a.specs['terminal'].parents,g.specs['terminal'].parents)
        for name in ('throttle','airframe','soc_delta'):
            self.assertEqual(a.specs[name],g.specs[name])

    def test_consistency_with_reference(self):
        g,h,best=prepare('S1',self.rows)
        for b in ('lfp','nmc'):
            points=[r['design'] for r in self.pool if r['design']['branch']==b][:3]
            post=g.fit(h,8192,10)
            vals=post.sample(points)
            w=np.logical_and.reduce([vals[k]<=0 for k in g.constraints])
            j=vals['terminal']
            ei,p=conditional.integral(post,points,best)
            np.testing.assert_allclose(ei,(w*np.maximum(best-j,0.)).mean(axis=1),atol=.018)
            p0=conditional.integral(post,points,None)[1]
            tail=conditional.integral(post,points,best,upper_tail=True)[1]
            np.testing.assert_allclose(p+tail,p0,atol=.004)
            np.testing.assert_allclose(p0,w.mean(axis=1),atol=.005)

    def test_no_solution_and_recovery(self):
        for method in ('C1','Flat'):
            x,d=conditional.decide(method,[dict(r,feasible=False) for r in self.rows],714000)
            self.assertEqual(d['phase'],'feasibility')
            self.assertIsNone(d['forecast']['p_joint'])
            self.assertEqual(d['forecast']['p_feasible'],d['forecast']['utility'])
            _,d=conditional.decide(method,[dict(r,status='failed',feasible=False) for r in self.rows],714000)
            self.assertEqual(d['phase'],'recovery')

    def test_single_point_agreement(self):
        g,h,best=prepare('S1',self.rows)
        post=g.fit(h,128,105)
        pts=[r['design'] for r in self.pool[:150]]
        scores=conditional.acquisition(g,post,pts,h,best)
        for i in (0,43,120,149):
            one=conditional.acquisition(g,post,[pts[i]],h,best)
            np.testing.assert_allclose(scores[i],one[0],atol=1.e-9)

    def test_embedding(self):
        x=initial(1103000)[0]
        r=encode(dict(x,taper=1.,eta=0.))
        self.assertEqual(sum(r[-3:-1]),0.)
        for eta in (0.,.3,.5):
            v=encode(dict(x,taper=.7,eta=eta))
            self.assertAlmostEqual(math.hypot(*v[-3:-1]),1.)

    def test_no_solution_pairs(self):
        records=[dict(seed=i,method=m,best=y) for i,p in enumerate(
            [(None,None),(3.,None),(None,1.),(5.,5.),(1.,3.)]) for m,y in zip(('S1','Network'),p)]
        a,=paired(records)
        self.assertEqual([a[k] for k in ('win','loss','tie','neither')],[2,1,1,1])
        self.assertEqual(a['delta'],-1.)

    def test_integrity(self):
        from research_v2.flight import digest
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'init_01.json'
            save(f,dict(row=self.rows[0]))
            f.with_suffix('.sha256').write_text(digest(f.read_bytes()))
            check_prefix(f.parent,714000,750,'C1',1,initial(714000))
            f.write_text('{}')
            with self.assertRaises(ValueError):
                check_prefix(f.parent,714000,750,'C1',1,initial(714000))

    def test_novel_seeds(self):
        self.assertEqual(len(set(SEEDS)),12)
        self.assertFalse(set(SEEDS)&set([831000,832000,861000,1189000]))
        self.assertEqual(len(SEEDS)*(12+len(METHODS)*36),4032)

    @skipUnless(importlib.util.find_spec('botorch'),'BoTorch optional')
    def test_botorch(self):
        from .external import decide
        for ok in (True,False):
            rows=self.rows if ok else [dict(r,feasible=False) for r in self.rows]
            x,d=decide(rows,714000)
            self.assertNotIn(x,[v['design'] for v in rows])
            f=d['forecast']
            self.assertAlmostEqual(d['score'],f['usability']*f['utility'])
            self.assertEqual(ok,f['incumbent'] is not None)
            self.assertTrue(0.<=f['p_feasible']<=1.)
            if not ok:
                self.assertAlmostEqual(f['utility'],f['p_feasible'],places=6)
