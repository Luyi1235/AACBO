"""Independent checks of equilibrium, event algebra, certificates and safeguards."""
import unittest
from dataclasses import replace
import numpy as np
from .robust import make,forms,choose,physical
from .arcs import sweep,at
from .proof import directions,accessible
from .sizing import model,optimum
from .continuous import verify_pairs
from .truss import truss
from .uncertain import minorants,robust_check
from .ritz import Galerkin
from .menu import coordinate


class Certificates(unittest.TestCase):
    def setUp(self):
        self.m,self.h,_ = make('hanger',310000)
        self.K = np.linalg.inv(self.h.audit_only())
        self.s = self.m.joint.start()

    def observe(self,s,x,a):
        t = self.m.loaded(x,a)
        y = physical(self.h,t,x)
        return self.m.update(s,x,a,y),y

    def test_reciprocity_and_exact_slice(self):
        state = self.s
        cols = []
        for x,a in [(3,.5),(3,1.6),(10,.8),(25,2.3)]:
            state,y = self.observe(state,x,a)
            cols.append(y)
            for bound in (state.lo,state.hi):
                np.testing.assert_allclose((bound-self.K)@np.array(cols).T,0,atol=1.e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(self.K-state.lo).min(),-1.e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(state.hi-self.K).min(),-1.e-10)
        self.assertEqual(state.factor().shape[1],16)
        repeat,_ = self.observe(state,3,.9)
        self.assertEqual(repeat.relevant,state.relevant)
        with self.assertRaises(ValueError):
            self.m.update(state,3,.5,cols[0]*1.03)
        with self.assertRaises(ValueError):
            self.m.update(self.s,3,.5,cols[0]*100)

    def test_fe_matches_condensed_variable_design(self):
        for x,a in [(5,.2),(43,.7),(121,2.4)]:
            t = self.m.loaded(x,a)
            np.testing.assert_allclose(t.inverse(self.K,[x])[0]@t.p,
                                       physical(self.h,t,x),atol=1.e-10)

    def test_events_match_full_posteriors(self):
        s,_ = self.observe(self.s,33,.4)
        ids,_,d = self.m.classify(s)
        prices = np.searchsorted(self.m.price[ids],self.m.price[ids])
        samples,w = s.draws(783,3)
        for x in ids[::max(1,len(ids)//3)]:
            Q = forms(self.m,s,ids,samples,[x])[0]
            for a in np.linspace(.123,2.76,4):
                estimates = []
                for K in samples:
                    t = self.m.loaded(x,a)
                    y = t.inverse(K,[x])[0]@t.p
                    post = self.m.update(s,x,a,y)
                    left,_,depth = self.m.classify(post)
                    estimates.append(depth[left].sum())
                self.assertAlmostEqual(at(Q,w,d[ids],prices,a),w@estimates,places=7)

    def test_all_open_sectors(self):
        rng = np.random.default_rng(4321)
        for _ in range(8):
            Q = rng.normal(size=(3,8,2,3))
            w = np.array([.15,.8,.05])
            depth = rng.integers(1,3,8)
            price = np.arange(8)//2*2
            pts = [0.,np.pi]
            for a,b,c in Q.reshape(-1,3):
                roots = np.roots([a-b,2*c,a+b])
                pts.extend(np.arctan(z.real)%np.pi for z in roots if np.isreal(z))
            pts.sort()
            for count in (True,False):
                val,arg,_ = sweep(Q,w,depth,price,count)
                need = min(at(Q,w,depth,price,(x+y)/2,count) for x,y in zip(pts,pts[1:]))
                self.assertAlmostEqual(val,need,places=8)
                self.assertAlmostEqual(at(Q,w,depth,price,arg,count),val,places=8)

    def test_inertia_oracle(self):
        i = np.flatnonzero(self.m.work(self.K,np.arange(len(self.m.price)))<self.m.cap)[0]
        for cap in (self.m.cap,2.,4.):
            m = replace(self.m,cap=cap)
            state = self.s
            V = directions(m,self.K,i)
            self.assertEqual(V.shape[1],m.classify(state)[2][i])
            for v in V.T:
                a = np.arctan2(v[1],v[0])
                state = m.update(state,i,a,physical(self.h,m.loaded(i,a),i))
            self.assertEqual(m.classify(state)[2][i],0)

    def test_sharp_bounds_dominate_projected_residuals(self):
        state = self.s
        rb = Galerkin(self.m)
        ids = np.arange(len(self.m.price))
        for x,a in [(12,1.8),(17,.6),(38,.1)]:
            state,y = self.observe(state,x,a)
            rb.add(x,a,y)
            rb.assess()
            self.assertTrue(np.all(self.m.work(state.hi,ids)>=rb.lower-1.e-10))
            self.assertTrue(np.all(self.m.work(state.lo,ids)<=rb.upper+1.e-10))

    def test_sample_weights_and_slice(self):
        state,y = self.observe(self.s,33,.4)
        K,w = state.draws(42,64)
        H = self.m.joint.H[33]
        det = np.linalg.det(K+H@H.T)
        np.testing.assert_allclose(w,det/det.sum(),rtol=1.e-10)
        np.testing.assert_allclose((K-self.K)@y,0,atol=1.e-10)
        self.assertAlmostEqual(coordinate(.5,2),.84375)

    def test_no_seed_leakage(self):
        m,_,_ = make('hanger',8181)
        for key in ('price','cap','P','blocks'):
            np.testing.assert_array_equal(getattr(m,key),getattr(self.m,key))
        self.assertEqual(choose(m,m.joint.start(),'point',1),choose(self.m,self.s,'point',1))
        self.assertEqual(accessible(m),10)

    def test_sizing_duality_and_boundary(self):
        rng = np.random.default_rng(13)
        Z = rng.normal(size=(100,2,2))
        Z = Z+Z.transpose(0,2,1)
        Z[:3] = [np.diag([1,-3]),np.diag([-1,-2]),np.diag([2,3])]
        w = np.exp(rng.normal(size=(100,2)))
        s,u = optimum(Z,w)
        self.assertTrue(np.all(s>=0))
        self.assertTrue(np.all(u*u<=w+1.e-10))
        self.assertGreater(np.min(np.linalg.eigvalsh(s[:,:,None]*np.eye(2)-Z)),-1.e-10)
        np.testing.assert_allclose(np.einsum('ni,nij,nj->n',u,Z,u),(s*w).sum(axis=1),atol=1.e-10)

    def test_single_critical_load_proves_sizing_lower_bound(self):
        for m,h,_ in (model('hanger',310000),truss(610000)):
            K = np.linalg.inv(h.audit_only())
            val,diff = verify_pairs(m,K)
            self.assertLess(diff,1.e-7)
            cost,sizes,*_ = m.solve(K)
            x = int(cost.argmin())
            a,_ = m.mode(K,x,sizes[x])
            t = m.loaded(x,sizes[x],a)
            state = m.update(m.joint.start(),t,physical(h,t,0))
            self.assertAlmostEqual(m.solve(state.hi)[0][x]/val,1.,places=7)
            # Two independent legal loads at this assembly also prove feasibility.
            t = m.loaded(x,sizes[x],a+np.pi/2)
            state = m.update(state,t,physical(h,t,0))
            self.assertAlmostEqual(m.solve(state.lo)[0][x]/val,1.,places=7)

    def test_robust_minorants(self):
        rng = np.random.default_rng(74)
        for _ in range(15):
            A = rng.normal(size=(10,10))
            D = A@A.T
            V = rng.normal(size=(10,5))
            E = rng.normal(size=V.shape)*.02
            for B in minorants(V,D@V+E,np.linalg.norm(E,axis=0)):
                self.assertGreater(np.linalg.eigvalsh(D-B).min(),-1.e-9)

    def test_exact_and_abstain(self):
        state = self.s
        acts,obs = [],[]
        while True:
            proposal = choose(self.m,state,'upper',1)
            if proposal is None:
                break
            state,y = self.observe(state,*proposal)
            acts.append(proposal)
            obs.append(y)
        self.assertEqual(robust_check(self.m,acts,obs,0.,0.),self.m.classify(state)[1])
        self.assertIsNone(robust_check(self.m,acts,obs,.2,.25))


if __name__=='__main__':
    unittest.main()
