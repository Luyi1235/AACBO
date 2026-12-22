import unittest
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from .model import build,single
from .value import gain,at,forecast,bayes
from .operator import Experiment,condition,contrasts,block,score
from .decision import moment,second
from .problems import problem,coordinates,mate
from .controlled import make,performance
from .trace import identify,transfer
from .flight_operator import nested
from .disjoint import records
from experiment_c_20261218.c4_problem import CELLS,LEVELS


class PhysicalTests(unittest.TestCase):
    def test_mates(self):
        a,p=coordinates(1921000)
        n=0
        for x in a:
            y=mate(x)
            if y is None:
                continue
            self.assertEqual(x,mate(y))
            self.assertIn(y['parallel'],LEVELS[y['branch']])
            self.assertAlmostEqual(CELLS[x['branch']][0]*x['parallel'],CELLS[y['branch']][0]*y['parallel'])
            n+=int(y in p)
        self.assertEqual(n,6)

    def test_identification(self):
        h,_=records(713000)
        x=h[0]
        t,dx,dy=identify(x)
        self.assertAlmostEqual(dx@(dy-t*dx),0.)
        r=transfer(x,x['row']['design'])
        self.assertAlmostEqual(r['energy'],x['row']['objective'])
        self.assertAlmostEqual(r['work'],r['from_W'])
        with self.assertRaises(ValueError):
            transfer(x,dict(x['row']['design'],climb=1.))

    def test_elimination(self):
        rng=np.random.default_rng(9)
        N=np.repeat(np.eye(7),2,axis=0)
        A=rng.normal(size=(14,2))
        coeff=np.array([5.,-1.])
        y=A@coeff+N@rng.normal(size=7)
        H,b=contrasts(A,N,y,.03)
        np.testing.assert_allclose(H@coeff,b)
        np.testing.assert_allclose(H.T@H,(A[0::2]-A[1::2]).T@(A[0::2]-A[1::2])/(2*.03**2))
        A[:,1]=2*A[:,0]
        H,_=contrasts(A,N,y,.03)
        self.assertEqual(H.shape,(1,2))


class Lookahead(unittest.TestCase):
    def setUp(self):
        self.h,self.r,self.m=problem(('broken',94,600,921000,True))
        self.pts=[a['design'] for a in self.r[:9]]
        self.law=build(self.h,self.pts,self.m)

    def test_integral(self):
        for b in (None,6.,0.):
            for c in (-1.,1.,9.):
                def f(u):
                    return norm.pdf(u,1.,2.)*(1. if b is None else np.clip(b-u,0.,b))
                v=quad(f,-np.inf,c)[0]
                self.assertAlmostEqual(gain(1.,2.,c,b),v,places=6)

    def test_mixture(self):
        a=self.law
        q=moment(a).work[0]
        np.testing.assert_allclose(q.cov+np.outer(q.mean,q.mean),
           sum(p*(m.cov+np.outer(m.mean,m.mean)) for p,m in zip(a.prob,a.work)))
        for p in [0.,1.,.7]:
            t=bayes(np.array([p,1-p]),2.,np.ones(2),np.ones(2))
            self.assertAlmostEqual(t[0],p)

    def test_report_can_be_really_hidden(self):
        a=second(self.law,0,self.r[0],False)
        b=second(self.law,0,{k:v for k,v in self.r[0].items() if k!='work'},False)
        self.assertEqual(a,b)
        self.assertNotEqual(a[0],0)
        f=second(self.law,1,dict(status='failed'),True)
        self.assertNotEqual(f[0],1)

    def test_private_no_innovation(self):
        for i in range(3):
            rest=np.delete(np.arange(len(self.pts)),i)
            raw=at(single(self.law,False),i,rest,33)
            self.assertAlmostEqual(raw['option'],0.,places=10)
            self.assertAlmostEqual(raw['classification'],0.,places=10)

    def test_nonnegative_and_one_successor(self):
        a=at(self.law,2,[0,1,4,5],23,5,11)
        self.assertGreaterEqual(a['option'],0.)
        self.assertAlmostEqual(a['full']-a['ordinary'],a['option'])
        b=at(self.law,2,[0],23)
        self.assertEqual(b['option'],0.)
        self.assertAlmostEqual(b['regime_only'],b['ordinary'])

    def test_first_feasible(self):
        cold=self.law._replace(best=None)
        a=at(cold,0,[1,2,3],2,5,7)
        self.assertTrue(0<=a['ordinary']<=a['full']<=1.00001)


class LinearExperiment(unittest.TestCase):
    def test_exact_conditional(self):
        e,_=make(3,'nominal')
        idx=e.indices(0,1)
        y=np.array([10.,2.])
        m,K=condition(e,0,y)
        B=e.cov[:e.n,idx]@np.linalg.inv(e.cov[np.ix_(idx,idx)])
        np.testing.assert_allclose(m,e.mean[:e.n]+B@(y-e.mean[idx]))
        np.testing.assert_allclose(K,e.cov[:e.n,:e.n]-B@e.cov[idx,:e.n],atol=1.e-12)
        self.assertAlmostEqual(m[0],10.)
        self.assertAlmostEqual(K[0,0],0.)

    def test_rank_and_no_signal(self):
        e,_=make(41,'null')
        self.assertEqual(block(e,2,1)[1].shape[1],0)
        self.assertAlmostEqual(score(e,2)['option'],0.)
        r,_=make(41,'nominal')
        self.assertEqual(block(r,2,1)[1].shape[1],1)

    def test_rotation_and_bound(self):
        rng=np.random.default_rng(91)
        n=4
        A=rng.normal(size=(n*3,n*3))
        V=A@A.T
        e=Experiment(np.full(n*3,8.),V,np.full(n,10.),10.)
        base,D=block(e,1,2)
        _,K=condition(e,1,np.ones(3))
        np.testing.assert_allclose(K,V[:n,:n]-np.outer(base,base)-D@D.T,atol=1.e-10)
        a=score(e,1,nextra=2,k=30,l=15)
        self.assertLessEqual(a['option'],a['bound']+1.e-10)
        b=nested(e,1,k=30,l=15)
        self.assertLessEqual(b['J'],b['JW'])
        self.assertLessEqual(b['JW'],b['JWS'])
        self.assertAlmostEqual(b['J'],a['ordinary'])
        self.assertLess(abs(a['full']-b['JWS']),.03)

    def test_independent_integration(self):
        e,_=make(17,'nominal')
        z=score(e,3,1,k=40,l=25)
        self.assertAlmostEqual(z['full'],performance(e,3,True,31,8192),delta=.01)
        self.assertAlmostEqual(z['ordinary'],performance(e,3,False,31,8192),delta=.01)
        self.assertLessEqual(z['static'],z['ordinary']+1.e-12)

    def test_last_channel_enclosure(self):
        from .bounds import Envelope
        rng=np.random.default_rng(1771)
        A=rng.normal(size=(12,12))
        e=Experiment(np.full(12,8.),A@A.T,np.array([9.,8.,10.,11.]),11.)
        env=Envelope(e,0,12,5)
        lo,hi=env.interval(32)
        a,b=env.interval(128)
        self.assertGreaterEqual(a,lo-1.e-10)
        self.assertLessEqual(b,hi+1.e-10)
        z=np.linspace(-7,7,1301)
        response=np.array([env.weight@env.endpoints(t).max(axis=1) for t in z])
        ref=env.base-env.weight@gain(env.mu,np.sqrt(env.sd**2+env.c**2),env.cap,env.b[:,None]).max(axis=1)
        approx=ref+np.trapezoid(response*norm.pdf(z),z)
        self.assertTrue(a<=approx<=b)

    def test_precision_ceiling_closed(self):
        from .ceiling import screen,summary,noiseless
        mu=np.array([6.,8.,9.]+[0.]*6)
        # Independent costs would tie two possible orders of the best pair.
        # W_0 instead explains some variation in the competing terminal costs.
        cov=np.eye(9)
        cov[1,3]=cov[3,1]=.68
        cov[2,3]=cov[3,2]=-.68
        cov[6:,6:]+=2*np.eye(3)
        e=Experiment(mu,cov,np.full(3,12.),11.)
        self.assertTrue(np.allclose(noiseless(e,2.).cov.diagonal(),1.))
        self.assertEqual(e.cov[6,6],3.)
        z=summary(screen(e,2.,32,11))
        self.assertEqual(z['status'],'closed')
        self.assertEqual(z['ordinary'],0)
        self.assertEqual(z['excluded'],2)
        with self.assertRaises(ValueError):
            noiseless(e,-1.)

    def test_precision_ceiling_open(self):
        from .ceiling import screen,summary,noiseless
        from .bounds import Envelope
        # Only the prospective slope at design 1 resolves its rivals.
        cov=np.eye(9)
        cov[0,7]=cov[7,0]=.68
        cov[2,7]=cov[7,2]=-.68
        cov[6:,6:]+=3*np.eye(3)
        e=Experiment(np.array([7.,7.02,7.01]+[0.]*6),cov,np.full(3,12.),11.)
        z=summary(screen(e,3.,32,11))
        self.assertEqual(z['status'],'open')
        self.assertNotEqual(z['ordinary'],1)
        lo=Envelope(noiseless(e,3.),1,24,7).interval(128)[0]
        hi=Envelope(e,1,24,7).interval(128)[1]
        self.assertGreater(lo,hi)
