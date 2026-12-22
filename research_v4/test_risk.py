import unittest
import numpy as np
from scipy.linalg import cho_solve
from scipy.stats import norm
from .bridge import graph, bridges
from .data import records
from .risk import gradient, Risk, shrink, switch, split
from .contrast import relevance, freeze
from .third import score
from .verify import matched


class Checks(unittest.TestCase):
    def setUp(self):
        self.rows,self.pool=records('broken',94,600,921000,20)
        self.link=bridges(graph(self.rows,(94,600),'Work',128,5)[0],self.rows)['nmc']
        self.r=Risk(self.link)

    def test_variance_identity(self):
        r=self.r
        a=r.link
        x=a.pooled.x[:4]+.002
        g=np.array([.4,-.7,.1,.6])
        p,t=a.pooled,a.target
        def contraction(gp):
            z=gp.kernel(gp.x,x,True)@g
            return z@cho_solve((gp.L,True),z)
        h=r.influence(x,g)
        v,b=r.terms(h)
        self.assertAlmostEqual(v,a.beta**2*a.w.scale2*(contraction(p)-contraction(t)),places=7)
        self.assertGreater(r.tau2,0)
        self.assertGreater(b,0)
        truth=shrink(v,b)
        for w in np.linspace(0,1,101):
            self.assertLessEqual((1-truth)**2*v+truth**2*b,(1-w)**2*v+w*w*b+1.e-9)

    def test_direction(self):
        r=self.r
        p=r.link.pooled
        K=p.L@p.L.T
        h=np.arange(1,r.donor.sum()+1)
        result=relevance(p.L,r.target,h)
        for k,i in enumerate(np.flatnonzero(r.target)):
            left=np.arange(len(K))!=i
            u=np.linalg.solve(K[left][:,left],K[left,i])[r.donor[left]]
            expected=(u@r.C@h)**2/((u@r.C@u)*(h@r.C@h))
            self.assertAlmostEqual(result[k],expected,places=8)

    def test_covariance_and_split(self):
        a=self.link
        x=a.pooled.x[:4]+.002
        private,work=a.predict(x)
        _,adjusted=self.r.coherent().predict(x)
        self.assertTrue(np.all(private[1]>=adjusted[1]-1.e-7))
        self.assertTrue(np.all(adjusted[1]>=work[1]-1.e-7))
        t=a.target
        D=a.y[self.r.target]-a.W[self.r.target]
        expected=cho_solve((t.L,True),D)@t.kernel(t.x,x,True)+a.w_all.alpha@a.pooled.kernel(a.pooled.x,x,True)
        np.testing.assert_allclose(expected,split(a).predict(x)[1][0],atol=1.e-8)

    def test_units_labels_and_switch(self):
        pts=[x['design'] for x in self.pool]
        change=[dict(r,work=1000*r['work']) for r in self.rows]
        for mode in ('Mean','Decision','Trace','Corrected'):
            left,right=[score(rows,pts,(94,600),43,mode) for rows in (self.rows,change)]
            self.assertEqual(left['chosen'],right['chosen'])
            self.assertAlmostEqual(left['weight'],right['weight'],places=8)
        a,c=np.array([2.,1.]),np.array([3.,4.])
        for w in (0,.25,.5,.75,1.):
            self.assertEqual(switch(a,c,0,1,(w,1-w))['chosen'],int(w>.5))
        self.assertEqual(shrink(0,0),0.)

    def test_sensitivity(self):
        z=norm.ppf((np.arange(100000)+.5)/100000)
        # Conditional feasibility indicator for N(m,s^2) below a threshold.
        p,m,s,t=.75,3.,.7,2.
        g=gradient(z,np.full_like(z,s),(m+s*z<t).astype(float),p)
        self.assertAlmostEqual(g.sum(),-p*norm.pdf((t-m)/s)/s,places=4)

    def test_fixed(self):
        pts=[x['design'] for x in self.pool]
        moves,q=freeze(self.rows,pts,(94,600),777)
        for m in ('Contrast','Point','Pair'):
            self.assertEqual(moves[m]['index'],q['j'] if moves[m]['lower']>0. else q['i'])
        self.assertEqual(len(list(matched())),9)

    def test_vector_correction_dominates(self):
        r=self.r
        a=r.s2*r.C
        b=r.tau2*r.M
        p=r.link.pooled
        x=p.x[:3]+.013
        coeff=np.array([.8,-.1,-.9])
        h=r.influence(x,coeff)
        w=np.linalg.solve(a+b,a@h)
        adj=r.coherent()
        donor=cho_solve((adj.pooled.L,True),p.kernel(p.x,x,True)@coeff)[r.donor]
        np.testing.assert_allclose(w,adj.beta*donor,atol=1.e-7)
        def loss(v):
            return (h-v)@a@(h-v)+v@b@v
        for u in (0.,.25,shrink(*r.terms(h)),.75,1.):
            d=u*h-w
            self.assertAlmostEqual(loss(u*h)-loss(w),d@(a+b)@d,places=7)
            self.assertLessEqual(loss(w),loss(u*h)+1.e-9)

    def test_minimal_endpoints(self):
        from .minimal import decide
        from .third import score,inputs
        from .margin import intervals
        from . import truss
        x=[truss.evaluate(p,'changed') for p in truss.inputs(1450000)]
        for rows,pts,mission in [(self.rows,[p['design'] for p in self.pool],(94,600)),
                                 (x[:12],[t['design'] for t in x[12:]],'truss')]:
            f,links,_,_,_=inputs(rows,pts,mission,121)
            info=intervals(links)
            a=decide(rows,pts,mission,121,'BinarySplit')
            b=score(rows,pts,mission,121,'Split')
            self.assertEqual(a['transfer'],b['chosen'])
            self.assertEqual(a['private'],b['private'])
            np.testing.assert_allclose(a['w'],[info[p['branch']].mid for p in pts])
            self.assertEqual(decide(rows,pts,mission,121,'BinaryJ')['private'],a['private'])

    def test_simple_matches_recipient_scale(self):
        from .simple import PhysicalGP
        rows,_=records('common',94,600,1611000,8)
        post,_=graph(rows,(94,600),'Work',128,121)
        n=0
        for b,v in bridges(post,rows).items():
            model=PhysicalGP(v.pooled,v.W,v.y,b)
            x=v.pooled.x[:4]+.017
            if model.share:
                n+=1
                expected=split(v).predict(x)[1]
                self.assertAlmostEqual(model.w.scale2,v.w.scale2)
            else:
                expected=v.predict(x)[0]
            np.testing.assert_allclose(model.predict(x)[0],expected,atol=1.e-8)
        self.assertGreater(n,0)
