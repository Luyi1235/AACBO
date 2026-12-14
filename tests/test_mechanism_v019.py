import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from aacbo import Config, Optimizer
from experiments import mechanism_v019 as m
from experiments import validate_mechanism_v019 as v


class TestMechanismV019(unittest.TestCase):
    def test_new_tasks_and_fixed_grid(self):
        for task in m.TASKS:
            base, points, bank, lookup, obs, valid = m.data(task)
            self.assertEqual(len(points), 216)
            self.assertEqual(len(lookup), 216)
            self.assertGreater(len(valid), 0)
            self.assertLess(len(valid), 216)
            self.assertTrue(all(np.isfinite(list(row["values"].values())).all()
                                for row in bank))

    def test_frozen_structure_weights_refit_components(self):
        base, points, bank, lookup, obs, valid = m.data("nmc_hotspot_gain")
        graph = m.graphs()["tau1_myopic"]
        history = [dict(design=points[i], values=bank[i]["values"], status="complete")
                   for i in range(m.INITIAL)]
        posterior = graph.fit(history, 16, 4300)
        weights = posterior.models["terminal"].weights.copy()
        augmented = history + [dict(design=points[150], values=bank[150]["values"],
                                    status="complete")]
        frozen = graph.fit(augmented, 16, 4300, frozen_weights={"terminal": weights})
        np.testing.assert_array_equal(frozen.models["terminal"].weights, weights)
        self.assertEqual(len(frozen.models["terminal"].components), 2)
        with self.assertRaises(ValueError):
            graph.fit(augmented, 16, 4300, frozen_weights={"terminal": [0.2, 0.2]})
        with self.assertRaises(ValueError):
            graph.fit(augmented, 16, 4300, frozen_weights={"unknown": [0.5, 0.5]})

    def test_zero_evidence_power_is_mechanism_voi_negative_control(self):
        base, points, bank, lookup, obs, valid = m.data("nmc_hotspot_gain")
        cfg = Config(seed=4300, initial=4, budget=6, draws=16, refine=0,
                     strata_limit=128, candidates=512, fantasies=2, shortlist=2,
                     value_mode="mechanism_voi")
        opt = Optimizer(m.graphs()["tau0_mechanism_voi"], cfg, revision=m.REVISION)
        opt.run(lambda p, i: bank[lookup[base.space.key(p)]])
        plans = [row["detail"]["plan"] for row in opt.history[4:]
                 if row["detail"].get("plan")]
        self.assertEqual(len(plans), 1)
        for plan in plans:
            self.assertEqual(plan["value_mode"], "mechanism_voi")
            for alternative in plan["alternatives"]:
                self.assertAlmostEqual(alternative["mechanism_value"], 0., places=12)
                self.assertAlmostEqual(alternative["score"], alternative["immediate"], places=12)
                self.assertAlmostEqual(
                    alternative["total_value"],
                    alternative["data_value"] + alternative["mechanism_value"],
                    places=12,
                )

    def test_value_mode_requires_fantasies(self):
        with self.assertRaises(ValueError):
            Config(value_mode="mechanism_voi")
        with self.assertRaises(ValueError):
            Config(fantasies=2, value_mode="unknown")

    def test_checkpoint_resume_and_summary(self):
        modes = ("tau0_myopic", "tau0_mechanism_voi")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = (root, "shared_curvature", 4300)
            v.block(job, modes=modes, budget=6, draws=16, fantasies=2, shortlist=2)
            path = root / "shared_curvature" / "4300.json"
            stamp = path.stat().st_mtime_ns
            v.block(job, modes=modes, budget=6, draws=16, fantasies=2, shortlist=2)
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            row = v.read(path)
            v.validate(row, "shared_curvature", 4300, methods=modes,
                       budget=6, draws=16, initial=4)
            summary = v.summarize(root, tasks=("shared_curvature",), seeds=(4300,),
                                  modes=modes, budget=6, initial=4, draws=16)
            self.assertEqual(summary["blocks"], 1)
            self.assertEqual(summary["trajectories"], 2)
            self.assertEqual(
                summary["decision_values"]["shared"]["tau0_mechanism_voi"]
                ["mean_mechanism_value"], 0.,
            )
            row["runs"]["tau0_mechanism_voi"]["decision_trace"][0]["selected"]["score"] += 1.
            with self.assertRaises(ValueError):
                v.validate(row, "shared_curvature", 4300, methods=modes,
                           budget=6, draws=16, initial=4)


if __name__ == "__main__":
    unittest.main()
