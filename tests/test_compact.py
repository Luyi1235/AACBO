import unittest
import numpy as np

from aacbo import Learned
from aacbo.gp import MechanismGP


class CompactTest(unittest.TestCase):
    def setUp(self):
        self.rows = [([x],b,x*x+(b=="b")*.6) for b in "ab" for x in (-1.,0.,.5,1.)]
        self.spec = Learned.mechanism("f",("x",))

    def test_affine_units(self):
        a = MechanismGP(self.spec, self.rows)
        b = MechanismGP(self.spec, [([x*100+30],k,y*1000-5) for (x,),k,y in self.rows])
        q = np.array([[.05],[.85]])
        m,s = a.predict(q,"a")
        u,v = b.predict(q*100+30,"a")
        np.testing.assert_allclose(a.weights,b.weights,atol=1e-10)
        np.testing.assert_allclose(m*1000-5,u)
        np.testing.assert_allclose(s*1000,v)

    def test_no_evidence_and_no_singular_constant_column(self):
        for rows in ([],self.rows[:4],[([1.],"a",3.)]*3):
            m = MechanismGP(self.spec,rows)
            np.testing.assert_allclose(m.weights,[1/3]*3)
            self.assertTrue(np.isfinite(m.predict(np.array([[1.]]),"b")).all())

    def test_isolated_does_not_use_other_labels(self):
        spec = Learned.mechanism("f",("x",),policy="isolated")
        q = np.array([[-1.],[.5]])
        a = MechanismGP(spec,self.rows[:4])
        b = MechanismGP(spec,self.rows[:4]+[([1000.],"b",20000.)])
        np.testing.assert_allclose(a.predict(q,"a"),b.predict(q,"a"))
        np.testing.assert_allclose(a.components[0].pair(q,q,"a","b")[-1],0.)

    def test_identifiable_structures(self):
        for label,delta in (("shared",lambda x:0.),("offset",lambda x:.6),
                            ("private",lambda x:1.5*x)):
            rows = [([x],b,x*x+(b=="b")*delta(x)) for b in "ab" for x in np.linspace(-1,1,8)]
            model = MechanismGP(self.spec,rows)
            self.assertEqual(max(model.structure,key=lambda h:model.structure[h]["weight"]),label)
            self.assertGreater(model.structure[label]["weight"],.9)
