import itertools
import unittest
import numpy as np
from .bridge import graph,bridges
from .data import records
from .score import projection,realized,Ledger
from .policy import forecast,choice,initialize
from .margin import press,band,Band,choose
from .truss import inputs,evaluate
from research_v2.benchmark import simulate
from research_v2.pools import C_SEEDS


class Physics(unittest.TestCase):
    def test_analytic_adapter(self):
        for case in ('common','reverse','local'):
            init,pool=records(case,94,600,923000,8)
            for r in init+pool:
                self.assertEqual(simulate(r['design'],94,600,case),
                                 {k:v for k,v in r.items() if k!='work'})
                self.assertGreater(r['work'],0)

    def test_truss(self):
        x=inputs(1450000)[0]
        y=dict(x,branch='B')
        w=evaluate(x,'aligned')['work']
        self.assertEqual(w,evaluate(y,'aligned')['work'])
        self.assertNotEqual(w,evaluate(y,'changed')['work'])
        self.assertGreater(evaluate(x,'aligned')['objective'],w)

    def test_work_equals_total(self):
        r,_=records('common',94,600,923000,8)
        r=[dict(x,work=x['objective']) for x in r]
        p,_=graph(r,(94,600),'Work',128,3)
        for b,L in bridges(p,r).items():
            x=L.target.x
            (mu,s),(m,t)=L.predict(x)
            self.assertAlmostEqual(L.beta,1.)
            self.assertAlmostEqual(L.frac,1.)
            all_m,all_s,_=L.pooled.project(x,b)
            np.testing.assert_allclose(m,all_m,atol=1.e-8)
            np.testing.assert_allclose(t,all_s/L.pooled.spread*np.sqrt(L.j.scale2),atol=1.e-7)
            self.assertTrue(np.all(t<s+1.e-7))

    def test_source_energy_exclusion(self):
        r,_=records('common',94,600,923000,8)
        other=[dict(t,objective=1.5*t['objective']) if t['design']['branch']=='lfp' else t for t in r]
        def model(rows):
            return bridges(graph(rows,(94,600),'Work',128,3)[0],rows)['nmc']
        m,n=model(r),model(other)
        np.testing.assert_allclose(m.predict(m.target.x),n.predict(m.target.x))
        other=[dict(t,work=t['work']*1000.) for t in r]
        np.testing.assert_allclose(model(other).predict(m.target.x),m.predict(m.target.x))

    def test_no_source_and_zero_work(self):
        r,_=records('common',94,600,923000,8)
        for data in [[t for t in r if t['design']['branch']=='nmc'],[dict(t,work=0.) for t in r]]:
            p,_=graph(data,(94,600),'Work',128,3)
            b=bridges(p,data)['nmc']
            local,shared=b.predict(b.target.x)
            np.testing.assert_allclose(local,shared,atol=1.e-7)

    def test_candidate_does_not_see_labels(self):
        r,pool=records('reverse',94,600,922000,8)
        books=initialize(r,(94,600),922000)['Gain']
        def action(rows):
            x=[a['design'] for a in rows]
            f=forecast(r,x,(94,600),'Gain',922013)
            return choice('Gain',books,f,x)['scores']
        np.testing.assert_array_equal(action(pool),action([dict(design=a['design']) for a in pool]))

    def test_forecast_gate_consistency(self):
        r,pool=records('local',94,600,921000,8)
        x=[a['design'] for a in pool]
        a=forecast(r,x,(94,600),'FullGate',921013)
        b=forecast(r,x,(94,600),'S1',921013)
        np.testing.assert_allclose(a['draws'][1],b['draws'][1],atol=1.e-10)
        old=forecast(r,[x[2]],(94,600),'Work',921013)
        new=forecast(r,x,(94,600),'Work',921013)
        np.testing.assert_allclose(old['draws'][:,0,:],new['draws'][:,2,:],atol=1.e-10)

    def test_first_feasibility(self):
        r,pool=records('common',94,600,923000,8)
        a=forecast([dict(t,feasible=False) for t in r],[pool[0]['design']],(94,600),'Work',11)
        self.assertIsNone(a['best'])
        self.assertTrue(np.isin(a['draws'],[0.,1.]).all())
        self.assertEqual(realized(dict(feasible=True,status='complete'),None),1.)


class Decisions(unittest.TestCase):
    def test_integral(self):
        a=np.array([.1,.2,.2,.6])
        b=np.array([0.,.1,.5,.8])
        d,n,base=projection(a,b,.3)
        g=(np.arange(10)+.5)/10
        A=(a[:,None]>g).mean(0)
        B=(b[:,None]>g).mean(0)
        for w in (0,.1,.5,1):
            direct=(((1-w)*A+w*B-(g<.3))**2).mean()
            self.assertAlmostEqual(base+d*w*w-2*n*w,direct)
        self.assertEqual(Ledger().weight,0.)

    def test_press(self):
        g=np.random.default_rng(77)
        x=g.normal(size=(10,4))
        k=x@x.T+np.eye(10)*.01
        y=g.normal(size=10)
        v=press(np.linalg.cholesky(k),y)
        for i in range(10):
            keep=np.arange(10)!=i
            expected=y[i]-k[i,keep]@np.linalg.solve(k[keep][:,keep],y[keep])
            self.assertAlmostEqual(v[i],expected)

    def test_interval_is_exact(self):
        g=np.random.default_rng(3)
        for _ in range(50):
            a,b=g.normal(size=(2,5))
            lo,w,hi=band(a,b)
            bound=min(a@a,b@b)
            for u in np.linspace(0,1,101):
                err=(1-u)*a+u*b
                self.assertEqual(err@err<=bound+1.e-12,lo<=u<=hi)
        self.assertEqual(band([0],[0]),Band(0,0,1))

    def test_switch_exact_and_stays_if_tied(self):
        g=np.random.default_rng(5)
        for _ in range(50):
            a,b=g.random((2,9))
            groups=np.repeat(np.arange(3),3)
            bands={k:band(*g.normal(size=(2,6))) for k in range(3)}
            res=choose(a,b,groups,bands,np.ones(9))
            margins=[]
            for w in itertools.product(*[(x.lo,x.hi) for x in bands.values()]):
                score=a+np.array(w)[groups]*(b-a)
                margins.append(score-score[res['private']])
            np.testing.assert_allclose(res['floor'],np.min(margins,axis=0),atol=1.e-12)
            self.assertGreaterEqual(res['floor'][res['chosen']],0.)
        h=choose([1.,0.],[0.,1.],['x','x'],{'x':Band(0,.5,1)},[0,0])
        self.assertEqual(h['chosen'],0)
