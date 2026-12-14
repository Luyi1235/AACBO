import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments import validate_trend_pair_v012 as replay


class ValidationReplayTest(unittest.TestCase):
    def test_manifest_reopens_after_json_roundtrip(self):
        config = {"stages": {3: ((97, 112), replay.MODES)},
                  "folds": {"97": {"fraction": 0.01}, "112": {"fraction": 0.02}}}
        with TemporaryDirectory() as tmp, patch.object(replay, "ProcessPoolExecutor") as pool:
            path = Path(tmp)
            executor = pool.return_value.__enter__.return_value

            def map_blocks(block, jobs):
                for root, label, seed, fraction in jobs:
                    checkpoint = root / str(label) / f"{seed}.json"
                    checkpoint.parent.mkdir(exist_ok=True)
                    if not checkpoint.exists():
                        checkpoint.write_text("{}")
                    yield label, seed

            executor.map.side_effect = map_blocks
            read = lambda p: json.loads(p.read_text())
            write = lambda p, data: p.write_text(json.dumps(data))
            for _ in range(2):
                replay.execute(path, config, (97, 112), (3100, 3101), True, read, write)
            changed = {**config, "stages": {}}
            with self.assertRaisesRegex(ValueError, "Manifest changed"):
                replay.execute(path, changed, (97, 112), (3100, 3101), True, read, write)

    def test_checkpoint_rejects_out_of_grid_id_even_with_matching_scores(self):
        valid = {0: 10.0}
        ids = list(range(12))
        runs = {}
        for mode, hypotheses in replay.STRUCTURES.items():
            weights = {name: {"weight": 1 / len(hypotheses)} for name in hypotheses}
            runs[mode] = dict(ids=ids.copy(), selection_s=1.0,
                              terminal_weights=[weights] * 8,
                              **replay._score(ids, valid, 10.0))
        replay._validate_runs(runs, 12, valid, 10.0)
        runs["binary"]["ids"][-1] = 12
        with self.assertRaisesRegex(ValueError, "Invalid trajectory"):
            replay._validate_runs(runs, 12, valid, 10.0)


if __name__ == "__main__":
    unittest.main()
