import unittest
import numpy as np
from threadpoolctl import threadpool_limits

from aacbo import Config, Graph, Guard, Known, Learned, Optimizer, Space
from examples.probe import compare, fixture


class Active(unittest.TestCase):
    def test_matched_evidence_and_revocation(self):
        graph, rows = fixture()
        def audit():
            return graph.fit(rows, 16, 1).models["response"].audit[0]
        self.assertEqual(audit()["reason"], "insufficient_overlap")
        rows.append(dict(status="complete", design=dict(branch="b", x=2.), values=dict(response=-.4)))
        self.assertEqual(audit()["reason"], "accepted")
        self.assertGreater(min(audit()["gains"]), 0)
        rows[-1]["values"]["response"] = 1.1
        self.assertEqual(audit()["reason"], "physical_disagreement")
        self.assertEqual(audit()["rho"], 0.)
        rows[-1]["status"] = "failed"
        self.assertEqual(audit()["matches"], 1)

    def test_disjoint_pairs_no_transfer_to_unauthorized_branch(self):
        with self.assertRaises(ValueError):
            Guard((("a","b"), ("b","c")), .2)
        space = Space({b: dict(x=(0.,1.)) for b in ("a","b","c")})
        n = Learned("y", ("x",), (1.,), 0., 1., "guarded", guard=Guard((("a","b"),), .2))
        graph = Graph(space, {b:[n] for b in space.branches}, "y", {})
        hist = [dict(design=dict(branch=b,x=x),status="complete",values=dict(y=x+.1))
                for b in ("a","b") for x in (0.,1.)]
        post = graph.fit(hist, 64, 42)
        self.assertEqual(post.models["y"].audit[0]["reason"], "accepted")
        mean, sd = post.models["y"].predict(np.array([[1.]]), "c")
        self.assertAlmostEqual(mean[0], 0.)
        self.assertAlmostEqual(sd[0], 1.)
        self.assertTrue((post.contrast(hist[0]["design"], hist[0]["design"])["y"] == 0).all())

    def test_only_continuation_depends_on_reassessing_the_guard(self):
        with threadpool_limits(1):
            frozen, adaptive = compare(0., fantasies=32)
        a, b = [r[1]["plan"]["alternatives"] for r in (frozen, adaptive)]
        self.assertEqual([p["design"] for p in a], [p["design"] for p in b])
        np.testing.assert_allclose([p["immediate"] for p in a], [p["immediate"] for p in b])
        self.assertTrue(any(p["changed_fantasies"] for p in b))
        self.assertTrue(any(abs(i["continuation"]-j["continuation"]) > 1e-5 for i,j in zip(a,b)))

    def test_rare_feasibility_last_call_and_no_fictitious_charges(self):
        space = Space({"a": dict(x=(0.,1.,2.,3.))})
        graph = Graph(space, {"a": [Learned("y", ("x",), (1.,), 0., 1.),
                                    Known("g", ("y",), lambda y: .5-y)]}, "y", {"g":1.})
        opt = Optimizer(graph, Config(initial=0, budget=2, draws=32, fantasies=8), revision="test")
        first = opt.ask()
        self.assertEqual(len(opt.history), 0)
        self.assertEqual(opt.ask(), first)
        for alt in first["detail"]["plan"]["alternatives"]:
            self.assertTrue(0 <= alt["total"] <= 1)
        opt.tell(first["id"], status="failed", reason="solver")
        last = opt.ask()
        self.assertNotIn("plan", last["detail"])
        self.assertNotEqual(last["design"], first["design"])
        opt.tell(last["id"], values=dict(y=1.))
        self.assertEqual(len(opt.history), 2)
        with self.assertRaises(StopIteration):
            opt.ask()
