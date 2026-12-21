import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.mechanism_v013 import (
    MODES, PACKS, TASKS, data, graphs, physical_features, response,
)
from experiments.validate_mechanism_v013 import _validate_runs, block, execute, plan, replay_block


class TestMechanismV013(unittest.TestCase):
    def test_grid_and_physical_features_match_graph_coordinates(self):
        graph, points, bank, lookup, observations, feasible = data("shared_control")
        self.assertEqual(len(points), 48)
        self.assertEqual(len(lookup), 48)
        self.assertGreater(len(feasible), 0)
        self.assertLess(len(feasible), len(points))
        for index in (0, 7, 23, 24, 39, 47):
            expected = physical_features(points[index])
            observed = observations[index]
            for name in ("dynamic", "induced", "dh", "curvature"):
                self.assertAlmostEqual(observed[name], expected[name], places=12)
        self.assertEqual(set(bank[0]["values"]), set(graph.specs))

    def test_perturbations_are_lfp_only_and_nonzero(self):
        nmc = dict(branch="nmc", parallel=150, speed=68.5, climb=2.7)
        lfp = dict(branch="lfp", parallel=240, speed=68.5, climb=2.7)
        baseline_nmc = response("shared_control", nmc)["values"]["terminal"]
        baseline_lfp = response("shared_control", lfp)["values"]["terminal"]
        for task in TASKS[1:]:
            self.assertEqual(response(task, nmc)["values"]["terminal"], baseline_nmc)
            self.assertNotAlmostEqual(
                response(task, lfp)["values"]["terminal"], baseline_lfp, places=7
            )

    def test_model_structures_are_exactly_the_registered_controls(self):
        expected = {
            "shared_cv": ("shared",),
            "private_cv": ("private",),
            "four_hypothesis": ("shared", "offset", "residual", "private"),
            "trend_pair": ("shared", "residual"),
            "binary": ("shared", "private"),
        }
        self.assertEqual(set(graphs()), set(MODES))
        for mode, names in expected.items():
            self.assertEqual(graphs()[mode].specs["terminal"].effects.names, names)

    def test_process_pool_preflight_checks_resume_and_manifest(self):
        with TemporaryDirectory() as tmp:
            execute(
                Path(tmp) / "preflight", plan(),
                ("shared_control", "local_efficiency"), (3100, 3101), True,
            )

    def test_paired_end_to_end_smoke_and_score_integrity(self):
        row = replay_block("local_efficiency", 3100, budget=6, draws=16)
        self.assertEqual(set(row["runs"]), set(MODES))
        starts = [row["runs"][mode]["ids"][:4] for mode in MODES]
        self.assertTrue(all(value == starts[0] for value in starts[1:]))
        for mode in MODES:
            self.assertEqual(len(row["runs"][mode]["ids"]), 6)
            self.assertEqual(len(row["runs"][mode]["terminal_weights"]), 2)
        graph, points, _, _, _, feasible = data("local_efficiency")
        _validate_runs(row["runs"], len(points), feasible, row["optimum"],
                       budget=6, initial=4)
        corrupt = {key: dict(value) for key, value in row["runs"].items()}
        corrupt["binary"] = dict(corrupt["binary"])
        corrupt["binary"]["ids"] = list(corrupt["binary"]["ids"])
        corrupt["binary"]["ids"][-1] = len(points)
        with self.assertRaisesRegex(ValueError, "Invalid trajectory"):
            _validate_runs(corrupt, len(points), feasible, row["optimum"],
                           budget=6, initial=4)
        with TemporaryDirectory() as tmp:
            job = (Path(tmp), "local_efficiency", 3100)
            first = block(job, budget=6, draws=16)
            checkpoint = Path(tmp) / "local_efficiency" / "3100.json"
            stamp = checkpoint.stat().st_mtime_ns
            second = block(job, budget=6, draws=16)
            self.assertFalse(first["resumed"])
            self.assertTrue(second["resumed"])
            self.assertEqual(checkpoint.stat().st_mtime_ns, stamp)


if __name__ == "__main__":
    unittest.main()
