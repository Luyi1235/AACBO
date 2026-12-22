"""Small tests. No simulator imports or external solver checkout required."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
import zipfile

import numpy as np
from scipy.optimize import check_grad

from .benchmark import simulate, adapted
from .controls import evidence
from .flight import evaluate, initial, C10, c
from .pools import archive, METHODS
from .policy import prepare, propose


class Methods(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = archive(713000)[0]

    def test_reference(self):
        with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
            for m, ref in [('M0','AACBO'), ('MixedBO','MixedBO')]:
                original = json.loads(z.read('seed_713000/'+ref+'_13.json'))
                x, d = propose(m, self.rows, 713000)
                self.assertEqual(x, original['row']['design'])
                for key in ['p_feasible','p_joint','pred_J','sd_J','usability']:
                    self.assertAlmostEqual(d['forecast'][key],original['detail']['forecast'][key],places=7)

    def test_scale(self):
        posts = []
        for m in ('S0','S1'):
            g, h, _ = prepare(m,self.rows)
            posts.append(g.fit(h,128,2026).models['terminal'].components[0])
        a, b = posts
        y = np.asarray([r['objective'] for r in self.rows if r['status']=='complete'])
        r = y - a.spec.mean - a.F @ a.effects.mean
        expected = np.linalg.norm(np.linalg.solve(a.L, r))/np.sqrt(len(r))
        self.assertAlmostEqual(expected,b.spread)
        x = b.x[:3] + .01
        mu, sd, _ = a.project(x,'nmc')
        mu1, sd1, _ = b.project(x,'nmc')
        np.testing.assert_allclose(mu,mu1)
        np.testing.assert_allclose(sd*expected,sd1)

    def test_mechanisms(self):
        for m in METHODS:
            g,h,_ = prepare(m,self.rows)
            for r in h:
                if r['values']:
                    x = g.observed(r['design'],r['values'])
                    for k, v in r['constraints'].items():
                        self.assertAlmostEqual(x[k],v)

    def test_synthetic(self):
        rows = [simulate(x,114,900,'local') for x in initial(921000)]
        for m in ('M1','ARD','Network'):
            g,h,_ = adapted(m,rows,114,900)
            for r in h:
                x = g.observed(r['design'],r['values'])
                self.assertAlmostEqual(x['reserve'], r['constraints']['reserve'])
        for case in ('common','local','reverse'):
            for x in initial(921000):
                u,v,w = [simulate(x,94,600,case,k)['objective'] for k in (20,40,80)]
                self.assertLess(abs(w-v), .001)
                self.assertLess(abs(v-u), .005)

    def test_evidence_gradient(self):
        rng = np.random.default_rng(2026)
        x = rng.normal(size=(3,8))
        d2 = (x[:,None,:]-x[:,:,None])**2
        classes = np.arange(8)%2
        args = d2, classes[:,None]!=classes, rng.normal(size=8), .0025
        err = check_grad(lambda t:evidence(t,*args)[0], lambda t:evidence(t,*args)[1],
                         np.array([-.1,.2,.3,.6]))
        self.assertLess(err,1.e-5)

    def test_no_solution(self):
        rows = [dict(r,feasible=False) for r in self.rows]
        _, detail = propose('S1',rows,713000)
        fc = detail['forecast']
        self.assertIsNone(fc['incumbent'])
        self.assertIsNone(fc['p_joint'])
        self.assertEqual(fc['utility'],fc['p_feasible'])
        lost = [dict(r,status='failed',objective=None,constraints={}) for r in rows]
        x,d = propose('S1',lost,713000)
        self.assertNotIn(x,[r['design'] for r in lost])
        self.assertEqual(d,{'phase':'recovery'})

    def test_charged_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.json'
            x = initial(831000)[0]
            with patch.object(c,'evaluate',side_effect=FloatingPointError) as sim:
                r = evaluate(path,x,{})
                self.assertEqual(r['status'],'failed')
                self.assertIsNone(r['objective'])
                self.assertEqual(evaluate(path,x,{}),r)
                sim.assert_called_once()
                with self.assertRaises(ValueError):
                    evaluate(path,x,dict(phase='other'))
            path.unlink()
            with patch.object(c,'evaluate',return_value={'flags':['energy']}):
                with self.assertRaises(RuntimeError):
                    evaluate(path,x,{})
                self.assertFalse(path.exists())

    def test_profile(self):
        from .profile import build
        g,h,_ = prepare('S1',self.rows)
        p,info = build(g,h)
        fitted = p.fit(h,128,15).models['terminal'].components
        self.assertEqual(len(fitted),1)
        m, = fitted
        self.assertEqual(m.effects.residual_share,info['residual_rho'])
        fit = info['fit']
        self.assertLessEqual(fit['nll'],min(fit['nll0'],fit['nll1']))
        self.assertAlmostEqual(fit['nll'], np.log(np.diag(m.L)).sum()+len(m.L)*np.log(m.spread))
        _,diag=build(g,[r for r in h if r['design']['branch']=='nmc'])
        self.assertIsNone(diag['fit'])
        self.assertEqual(diag['residual_rho'],0.)

    def test_altitude_geometry(self):
        from .altitude import job
        x = c.decode('lfp',[1.,1.,1.,.5,.6,.8,1.,0.])
        j = job(x,'worst_case')
        self.assertEqual(j['legs'][1]['start_m'],1000.)
        self.assertGreater(j['legs'][1]['dx_m'],0.)
        self.assertAlmostEqual(sum(q['dx_m'] for q in j['legs']),102000.,places=5)

    def test_confirm_checkpoint(self):
        from .confirm import trial
        from .flight import save
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i,r in enumerate(self.rows,1):
                save(root/'750'/'713000'/f'init_{i:02d}.json',dict(row=r))
            with patch('research_v2.confirm.evaluate',return_value=dict(status='failed',feasible=False)):
                a=trial((root,750,713000,'P1',13,13))
                self.assertEqual(a['failed'],1)
                self.assertEqual(a['J'],a['J12'])
