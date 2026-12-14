import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.special import softmax
from aacbo import EffectFamily, Graph
from dataclasses import replace
from experiments import mechanism_v018 as m
from experiments import validate_mechanism_v018 as v


class TestMechanismV018(unittest.TestCase):
    def test_new_tasks_and_grid(self):
        for task in m.TASKS:
            base,points,bank,lookup,obs,valid=m.data(task)
            self.assertEqual(len(points),216)
            self.assertEqual(len(lookup),216)
            self.assertGreater(len(valid),0)
            self.assertLess(len(valid),216)
            self.assertTrue(all(np.isfinite(list(row["values"].values())).all()
                                for row in bank))

    def test_tempered_evidence_formula(self):
        base,points,bank,lookup,obs,valid=m.data("nmc_parasitic_drag")
        history=[dict(design=points[i],values=bank[i]["values"],status="complete")
                 for i in range(4)]
        for mode,power in m.MODE_POWER.items():
            model=m.graphs()[mode].fit(history,128,4200).models["terminal"]
            ll=np.array([x["log_evidence"] for x in model.structure.values()])
            expected=softmax(np.log([.5,.5])+power*ll)
            self.assertTrue(np.allclose(model.weights,expected,rtol=1e-12,atol=1e-12))
            if power==0:
                self.assertTrue(np.allclose(model.weights,[.5,.5]))
        spec=base.specs["terminal"]
        shared,residual=spec.effects.options[0],spec.effects.options[2]
        with self.assertRaises(ValueError):
            EffectFamily(("shared","residual"),(shared,residual),(.5,.5),evidence_power=-.1)
        with self.assertRaises(ValueError):
            EffectFamily(("shared","residual"),(shared,residual),(.5,.5),evidence_power=1.1)

    def test_branch_specific_physics(self):
        p=dict(branch="nmc",parallel=150,speed=59.,climb=2.5)
        q=dict(branch="lfp",parallel=225,speed=59.,climb=2.5)
        self.assertNotAlmostEqual(m.response("nmc_parasitic_drag",p)["values"]["terminal"],
                                  m.response("shared_smooth",p)["values"]["terminal"])
        self.assertAlmostEqual(m.response("nmc_parasitic_drag",q)["values"]["terminal"],
                               m.response("shared_smooth",q)["values"]["terminal"])
        q_hot=dict(q,speed=69.)
        self.assertGreater(m.response("lfp_local_loss",q_hot)["values"]["terminal"],
                           m.response("shared_smooth",q_hot)["values"]["terminal"])

    def test_end_to_end_checkpoint_resume_and_summary(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            tasks=("shared_smooth","nmc_parasitic_drag")
            for task in tasks:
                v.block((root,task,4200))
            paths=[root/t/"4200.json" for t in tasks]
            stamps=[p.stat().st_mtime_ns for p in paths]
            for task in tasks:
                v.block((root,task,4200))
            self.assertEqual(stamps,[p.stat().st_mtime_ns for p in paths])
            summary=v.summarize(root,tasks,(4200,))
            self.assertEqual(summary["blocks"],2)
            self.assertEqual(summary["trajectories"],16)
            self.assertIn("brier",summary["calibration"]["shared"]["tau1"])
            self.assertIn("brier",summary["calibration"]["heterogeneous"]["tau1"])
            row=v.read(paths[1])
            row["runs"]["tau0"]["terminal_weights"][0]["residual"]["weight"]=.6
            with self.assertRaises(ValueError):
                v.validate(row,"nmc_parasitic_drag",4200)


if __name__=="__main__":
    unittest.main()
