"""Regression checks for aligned, optional evaluator training-data exports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from smart_buildings import evaluate


class ToyTracker:
    """Small deterministic trajectory that deliberately reuses array storage."""

    def __init__(self, stop="terminated"):
        self.stop = stop

    def reset(self):
        self.last_obs = np.array([1.0, 10.0], dtype=np.float32)
        self.rewards = []

    def step(self, action):
        reward = float(action["continuous_action"][0])
        self.rewards.append(reward)
        self.last_obs += [1.0, 10.0]
        # A consumer may modify the commands after accepting them.
        action["continuous_action"][:] = -1
        action["discrete_action"][:] = 0
        done = len(self.rewards) == 2
        return (self.last_obs, reward, done and self.stop == "terminated",
                done and self.stop == "truncated", {})


class ToyPolicy:
    def get_action(self, obs):
        return {"continuous_action": np.array([obs[0] / 4]),
                "discrete_action": np.array([1])}


class RolloutExportTest(unittest.TestCase):
    def setUp(self):
        self.env = SimpleNamespace(action_spec=lambda: {
            "continuous_action": SimpleNamespace(shape=(1,)),
            "discrete_action": SimpleNamespace(shape=(1,)),
        })
        self.metadata = {
            "schema_version": 1,
            "building_metadata": {
                "observation_field_names": ["temperature", "time"],
                "n_continuous_action": 1,
                "n_discrete_action": 1,
                "observation_normalization_metadata": {
                    "temperature": {"sample_mean": np.float32(2.0)},
                },
            },
        }

    def collect(self, stop="terminated", steps=5):
        records = []
        summary = evaluate.run_policy(
            self.env, ToyTracker(stop), ToyPolicy(), steps, rollout_records=records
        )
        return records, summary

    def test_cli_export_is_opt_in(self):
        self.assertFalse(evaluate.build_arg_parser().parse_args([]).save_rollouts)
        self.assertTrue(evaluate.build_arg_parser().parse_args(
            ["--save-rollouts"]).save_rollouts)

    def test_pre_action_copies_survive_mutation_and_match_rewards(self):
        records, summary = self.collect()
        self.assertEqual(summary["num_steps"], 2)
        self.assertEqual(summary["total_reward"], 0.75)
        with TemporaryDirectory() as tmp:
            evaluate.save_rollout(records, Path(tmp), self.metadata)
            with np.load(Path(tmp) / "rollout.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["observations"], [[1, 10], [2, 20]])
                np.testing.assert_array_equal(data["continuous_actions"], [[0.25], [0.5]])
                np.testing.assert_array_equal(data["discrete_actions"], [[1], [1]])
                np.testing.assert_array_equal(data["rewards"], [0.25, 0.5])
                np.testing.assert_array_equal(data["step"], [0, 1])
                np.testing.assert_array_equal(data["terminated"], [False, True])
                np.testing.assert_array_equal(data["truncated"], [False, False])
                self.assertEqual(data["continuous_actions"].dtype, np.float32)
                self.assertEqual(data["discrete_actions"].dtype, np.int32)
                self.assertTrue(all(data[key].dtype.kind != "O" for key in data.files))
            meta = json.loads((Path(tmp) / "rollout_metadata.json").read_text())
            self.assertEqual(meta["num_steps"], 2)
            self.assertEqual(meta["building_metadata"]["observation_normalization_metadata"]
                             ["temperature"]["sample_mean"], 2.0)

    def test_truncation_keeps_last_sample_and_default_run_has_same_return(self):
        records, recorded = self.collect(stop="truncated")
        plain = evaluate.run_policy(self.env, ToyTracker("truncated"), ToyPolicy(), 5)
        self.assertEqual(recorded["total_reward"], plain["total_reward"])
        with TemporaryDirectory() as tmp:
            evaluate.save_rollout(records, Path(tmp), self.metadata)
            with np.load(Path(tmp) / "rollout.npz") as data:
                np.testing.assert_array_equal(data["terminated"], [False, False])
                np.testing.assert_array_equal(data["truncated"], [False, True])

    def test_empty_run_preserves_shapes(self):
        records, summary = self.collect(steps=0)
        self.assertEqual(summary["num_steps"], 0)
        with TemporaryDirectory() as tmp:
            evaluate.save_rollout(records, Path(tmp), self.metadata)
            with np.load(Path(tmp) / "rollout.npz") as data:
                self.assertEqual(data["observations"].shape, (0, 2))
                self.assertEqual(data["continuous_actions"].shape, (0, 1))
                self.assertEqual(data["discrete_actions"].shape, (0, 1))

    def test_nonfinite_wrong_shape_and_out_of_range_fail_before_writing(self):
        cases = [("observation", np.array([np.nan, 10])),
                 ("observation", np.array([1])),
                 ("reward", np.inf),
                 ("continuous_action", np.array([1.5])),
                 ("discrete_action", np.array([2]))]
        for key, value in cases:
            with self.subTest(key=key, value=value), TemporaryDirectory() as tmp:
                records, _ = self.collect()
                records[0][key] = value
                with self.assertRaises(ValueError):
                    evaluate.save_rollout(records, Path(tmp), self.metadata)
                self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
