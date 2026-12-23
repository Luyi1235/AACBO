"""No solver or historical observations required. Mock MDA outputs never enter production."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from . import machine as m
from . import model,linked
from research_v2 import benchmark,policy
from research_v12 import ports

def fixture(job):
    x={k:job[k] for k in ports.INPUT}
    if x['eta'] is None:x['eta']=0.
    row=benchmark.simulate(x,102,750,'common')
    j=row['objective']
    g=row['constraints']
    cap=row['capacity']
    kg=5670+g['overweight']
    soc=1-(.5+g['reserve'])
    throttle=max(.02,1+g['throttle'])
    return dict(flags=[],kg=kg,min_soc=soc,throttle_max=throttle,throttle_min=.01,
        terminal_kWh=j,objective_kWh=j,pack_kg=kg-row['airframe'],capacity_kWh=cap,
        feasible=(kg<=5670 and soc>=.65 and throttle<=1),
        segments={str(i):dict(terminal_kWh=j/4) for i in range(4)})

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=m.SEEDS[0]
        cls.x=m.f.initial(cls.seed)
        cls.rows=[m.f.c.record(x,fixture(m.f.c.job(x,'fixture'))) for x in cls.x]

    def test_hierarchy(self):
        for s in m.SEEDS:
            x=m.f.initial(s)
            self.assertEqual({model.groups(r)[3] for r in x},set(range(6)))
        self.assertEqual(m.COST(*m.STAGES['pilot']),396)
        self.assertEqual(m.COST(*m.STAGES['full']),4464)

    def test_prior(self):
        x=pd.DataFrame(self.x)
        mu,_,pack,_,_,_=ports.priors(x)
        mass=mu[0]+pack
        np.testing.assert_allclose(linked.energy_mean(x,mass[:,None])[:,0],mu[1],atol=1e-10,rtol=0)
        np.testing.assert_allclose(linked.discharge(x,mu[1][:,None])[:,0],mu[2],atol=1e-12,rtol=0)

    def test_weights_and_flow(self):
        for a in linked.MODES:
            g,h,_=linked.prepare(a,self.rows)
            p=g.fit(h,128,77)
            np.testing.assert_allclose(p.w.sum(1),1)
            if a=='LinkedTied':
                for v in p.choice:np.testing.assert_array_equal(v,p.choice[0])
            if a=='LinkedAll':np.testing.assert_equal(p.w[:,0],np.ones(4))
            if a=='LinkedPair':np.testing.assert_equal(p.w[:,3],np.ones(4))
            test=m.f.initial(m.SEEDS[1])
            draw=p.sample(test)
            C=np.array([m.f.c.job(x,'t')['capacity_kWh'] for x in test])
            np.testing.assert_allclose(draw['reserve']+.35,(draw['terminal']+draw['depletion'])/C[:,None])
            np.testing.assert_allclose(draw['overweight'],draw['mass']-5670)
            np.testing.assert_allclose(p.sample(test[:1])['terminal'],draw['terminal'][:1],atol=1e-9)
            if a=='Linked':
                _,K,_,_,_=linked.priors(pd.DataFrame(self.x+test))
                d=np.array(p.delta)
                ll,_,_=ports.fit(np.zeros((4,len(self.x+test))),K,d,p.ids,np.arange(len(self.x),len(self.x+test)))
                np.testing.assert_allclose(p.w,ports.routing(ll,'Port'),atol=1e-9)

    def test_baselines(self):
        for a,base in [('MixedBO','MixedBO'),('Equal','M0')]:
            x,d=model.propose(a,self.rows,self.seed)
            y,q=policy.propose(base,self.rows,self.seed)
            self.assertEqual(x,y)
            self.assertAlmostEqual(d['score'],q['score'])

    def test_proposals(self):
        for a in m.ARMS:
            x,d=m.suggest(self.seed,a,13,self.rows)
            self.assertNotIn(x,self.x)
            m.f.c.job(x,'check')
            if a not in ('GA','Random'):self.assertIn('forecast',d)

    def test_resume(self):
        with TemporaryDirectory() as tmp,patch.object(m.f.c,'evaluate',side_effect=fixture) as solver:
            root=Path(tmp)
            m.f.save(root/'manifest.json',{'test':1})
            m.trajectory(root,self.seed,'init',12)
            t=m.trajectory(root,self.seed,'Linked',13)
            self.assertEqual(solver.call_count,13)
            self.assertEqual(m.trajectory(root,self.seed,'Linked',13),t)
            self.assertEqual(solver.call_count,13)
            path=root/'raw'/str(self.seed)/'Linked_13.json'
            path.with_suffix('.sha256').unlink()
            self.assertEqual(m.trajectory(root,self.seed,'Linked',13),t)
            self.assertEqual(solver.call_count,13)
            path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaises(RuntimeError):m.trajectory(root,self.seed,'Linked',13)

    def test_paired(self):
        def trace(v):
            hist=[]
            for j in range(24):
                ok=j>=12 and v is not None
                hist.append(dict(row=dict(status='complete',feasible=ok,objective=v if ok else 100.,
                            design={},constraints={}),seconds=1.,detail=dict(selection_s=0.,info={})))
            return hist
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            m.summarize({(1,'Linked'):trace(70.),(1,'Equal'):trace(71.),
                (2,'Linked'):trace(72.),(2,'Equal'):trace(None)},out)
            r=pd.read_csv(out/'paired.csv').iloc[-1]
            self.assertEqual((r.matched,r.only_linked,r.win,r.saving_kWh),(1,1,1,1.))

    def test_failed_calls(self):
        with TemporaryDirectory() as tmp,patch.object(m.f.c,'evaluate',side_effect=FloatingPointError()) as solver:
            root=Path(tmp)
            m.f.save(root/'manifest.json',{'test':2})
            m.trajectory(root,self.seed,'init',12)
            trace=m.trajectory(root,self.seed,'Linked',13)
            self.assertEqual(trace[-1]['detail']['info']['phase'],'recovery')
            self.assertEqual(solver.call_count,13)
            self.assertFalse(any(d['row']['feasible'] for d in trace))
            m.trajectory(root,self.seed,'Linked',13)
            self.assertEqual(solver.call_count,13)
if __name__=='__main__':unittest.main()
