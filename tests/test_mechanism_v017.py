import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from experiments import mechanism_v017 as m
from experiments import validate_mechanism_v017 as v


class TestMechanismV017(unittest.TestCase):
    def test_all_tasks_and_blackbox_observations(self):
        for task in m.TASKS:
            base,pts,bank,lookup,obs,valid=m.data(task)
            self.assertEqual(len(pts),216)
            self.assertGreater(len(valid),0)
            self.assertLess(len(valid),216)
            for mode in ("blackbox_mixed","blackbox_private"):
                g=m.graphs()[mode]
                for i in (0,53,108,215):
                    observed=g.observed(pts[i],m.observation(mode,bank,obs,i)["values"])
                    for k in (g.objective,*g.constraints):
                        self.assertAlmostEqual(observed[k],obs[i][k],places=12)

    def test_branch_swaps_and_prior_controls(self):
        p=dict(branch="nmc",parallel=145,speed=66.,climb=2.5)
        q=dict(branch="lfp",parallel=232,speed=66.,climb=2.5)
        self.assertAlmostEqual(m.response("nmc_local_gain",p)["values"]["terminal"],
                               m.response("lfp_local_gain",q)["values"]["terminal"])
        self.assertLess(m.response("nmc_local_gain",p)["values"]["terminal"],
                        m.response("shared_smooth",p)["values"]["terminal"])
        self.assertGreater(m.response("nmc_local_loss",p)["values"]["terminal"],
                           m.response("shared_smooth",p)["values"]["terminal"])
        gs=m.graphs()
        for scale in ("raw","domain"):
            family=gs[scale+"_pair"].specs["terminal"].effects
            for mode in ("shared","private","fixed"):
                f=gs[scale+"_"+mode].specs["terminal"].effects
                self.assertEqual(f.options[0].sd,family.options[0].sd)
            self.assertFalse(gs[scale+"_fixed"].specs["terminal"].effects.update)

    def test_end_to_end_resume_summary(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            job=(root,"nmc_local_gain",4100)
            v.block(job)
            path=root/"nmc_local_gain"/"4100.json"
            stamp=path.stat().st_mtime_ns
            v.block(job)
            self.assertEqual(path.stat().st_mtime_ns,stamp)
            s=v.summarize(root,("nmc_local_gain",),(4100,))
            self.assertEqual(s["trajectories"],10)
            row=v.read(path)
            row["runs"]["raw_pair"]["ids"][-1]=216
            with self.assertRaises(ValueError):
                v.validate(row,"nmc_local_gain",4100)


if __name__=="__main__":
    unittest.main()
