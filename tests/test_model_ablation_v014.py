"""Tests for the experimental v014 model family; no production algorithm changes."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments import model_ablation_v014 as v
from experiments import mechanism_v013 as old


class TestModelV014(unittest.TestCase):
    def test_domain_prior_floor_and_marginals(self):
        p=v.prior_spec()
        self.assertGreater(p["scaled"][p["parents"].index("dh")+1],
                           p["raw"][p["parents"].index("dh")+1])
        for before,after,width in zip(p["raw"][1:],p["scaled"][1:],p["spans"]):
            self.assertGreaterEqual(after,before)
            self.assertGreaterEqual(after*width+1e-12,p["residual_sd"])
        for mode in v.NEW:
            graph=v.graphs()[mode]
            family=graph.specs["terminal"].effects
            for e in family.options:
                self.assertEqual(e.sd,family.options[0].sd)
                self.assertEqual(e.mean,family.options[0].mean)
            self.assertEqual(graph.specs["terminal"].sd,old.graphs()["shared_cv"].specs["terminal"].sd)
            self.assertEqual(graph.specs["terminal"].nugget,old.graphs()["shared_cv"].specs["terminal"].nugget)
            for k in graph.specs.keys()-{"terminal"}:
                self.assertEqual(graph.specs[k],old.graphs()["shared_cv"].specs[k])
        for m in ("hierarchy_raw","hierarchy_scaled"):
            f=v.graphs()[m].specs["terminal"].effects
            self.assertAlmostEqual(f.prior[0],.5)
            self.assertAlmostEqual(sum(f.prior[1:]),.5)
            self.assertEqual(tuple(e.share[0] for e in f.options),(1.,1.,.75,0.))
            self.assertEqual(tuple(e.residual_share for e in f.options),(1.,0.,0.,0.))

    def test_one_branch_evidence_and_psd(self):
        g=v.graphs()["hierarchy_scaled"]
        _,points,bank,_,obs,_=old.data("climb_power")
        hist=[dict(design=points[i],values=bank[i]["values"],status="complete") for i in (0,3,7)]
        post=g.fit(hist,128,3100).models["terminal"]
        np.testing.assert_allclose(post.weights,[.5,1/6,1/6,1/6])
        ids=[0,1,24,25]
        x=np.array([[obs[i][k] for k in post.spec.parents] for i in ids])
        labels=np.array([points[i]["branch"] for i in ids])
        for comp in post.components:
            K=comp.kernel(x,x,labels[:,None]==labels)
            self.assertGreaterEqual(np.linalg.eigvalsh(K).min(),-1e-8)
            np.testing.assert_allclose(K.diagonal(),post.components[0].kernel(x,x,True).diagonal())
        private=post.components[-1]
        np.testing.assert_allclose(private.kernel(x[:2],x[2:],False),0.)

    def test_full_replay_fixed_history_and_resume(self):
        task,seed="climb_power",3100
        # Produce a local reference with this environment's numerical versions,
        # without relying on archived Windows floating point values in CI.
        from experiments.validate_mechanism_v013 import replay_block
        baseline=replay_block(task,seed)
        with TemporaryDirectory() as tmp, patch.object(v,"load_baseline",return_value=baseline):
            root=Path(tmp)
            self.assertEqual(v.block((root,task,seed)),(task,seed))
            path=root/task/f"{seed}.json"
            stamp=path.stat().st_mtime_ns
            row=v.read(path)
            self.assertEqual(len(row["runs"]),len(v.NEW))
            self.assertEqual(v.block((root,task,seed)),(task,seed))
            self.assertEqual(path.stat().st_mtime_ns,stamp)
            result=v.summarize(root,(task,),(seed,))
            self.assertEqual(result["new_trajectories"],6)
            self.assertEqual(result["replications"],1)
            self.assertEqual(set(result["groups"]["all"]),set(v.MODES))
            row["runs"]["scaled_pair"]["ids"][-1]=99
            with self.assertRaises(ValueError):
                v.validate(row,task,seed,baseline)


if __name__=="__main__":
    unittest.main()
