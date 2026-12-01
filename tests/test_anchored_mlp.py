"""Anchor parity, bounded action corrections, artifact integrity and acceptance gate."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from smart_buildings.learning import anchored_mlp as anchored
from smart_buildings.learning.anchored_validation import SETTINGS, summarize
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS
from smart_buildings.learning.zone_baseline import RidgeModel, LearnedZonePolicy
from smart_buildings.learning.zone_mlp import MLPNumpyModel, train_mlp_torch
from smart_buildings.learning.train_anchored_mlp import sampled_episode
from test_zone_mlp import make_building_meta, make_obs_sequence, make_random_mlp


class AnchoredTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.meta = make_building_meta({"ahu_1": ["room_1", "room_2"], "ahu_2": ["room_3"]})
        # Real competition setpoint observations are raw Kelvin (no normalizer).
        for field in ("zone_air_heating_temperature_setpoint_sensor", "zone_air_cooling_temperature_setpoint_sensor"):
            self.meta["observation_normalization_metadata"].pop(field)
        self.obs = make_obs_sequence(self.meta, steps=8)
        for i, name in enumerate(self.meta["observation_field_names"]):
            if name.endswith("heating_temperature_setpoint_sensor"):
                self.obs[:, i] = 293.15
            elif name.endswith("cooling_temperature_setpoint_sensor"):
                self.obs[:, i] = 297.15
        rng = np.random.default_rng(42)
        ridge = RidgeModel.fit(rng.normal(size=(128, 18)), rng.uniform(-1, 1, (128, 2)))
        ridge.save(self.root / "zone_ridge.npz")
        make_random_mlp(hidden=8, blocks=1).save(self.root / "zone_mlp_residual.npz")
        self.ridge_hash = anchored.sha256_file(self.root / "zone_ridge.npz")
        self.hash_patch = patch.object(anchored, "RIDGE_SHA256", self.ridge_hash)
        self.hash_patch.start()
        self.config = {"schema": anchored.BUNDLE_SCHEMA, "ridge_sha256": self.ridge_hash,
                       "mlp_sha256": anchored.sha256_file(self.root / "zone_mlp_residual.npz"),
                       "feature_version": "zone-v2", "residual_limit": .15,
                       "sensor_band": True, "worst_zone": True, "pump_fix": False}
        self.write_config()

    def write_config(self):
        (self.root / "anchor_config.json").write_text(json.dumps(self.config))

    def tearDown(self):
        self.hash_patch.stop()
        self.temp.cleanup()

    def test_alpha_zero_matches_standalone_reference_for_sequence(self):
        # Separate legacy Ridge implementation, configured as actual V5 flags.
        legacy = LearnedZonePolicy(self.meta, None, self.root / "zone_ridge.npz")
        legacy.teacher.USE_SENSOR_BAND = True
        legacy.teacher.USE_WORST_ZONE = True
        candidate = anchored.AnchoredZoneMLPPolicy(self.meta, None, self.root, alpha=0)
        for obs in self.obs:
            expected, got = legacy.get_action(obs), candidate.get_action(obs)
            for field in got:
                np.testing.assert_array_equal(expected[field], got[field])

    def test_correction_only_changes_zones_and_respects_bound(self):
        reference = anchored.AnchoredZoneMLPPolicy(self.meta, None, self.root, alpha=0)
        candidate = anchored.AnchoredZoneMLPPolicy(self.meta, None, self.root, alpha=.25)
        zone_indices = candidate.encoder.action_indices.ravel()
        plant = np.setdiff1d(np.arange(self.meta["n_continuous_action"]), zone_indices)
        for obs in self.obs:
            base, got = reference.get_action(obs), candidate.get_action(obs)
            np.testing.assert_array_equal(base["continuous_action"][plant], got["continuous_action"][plant])
            np.testing.assert_array_equal(base["discrete_action"], got["discrete_action"])
            delta = np.abs(base["continuous_action"][zone_indices] - got["continuous_action"][zone_indices])
            self.assertLessEqual(float(delta.max()), .25 * .15 + 1e-7)
        self.assertEqual(candidate.prediction_steps, len(self.obs))
        self.assertEqual(candidate.fallback_steps, 0)

    def test_invalid_alpha_hash_or_plant_is_rejected(self):
        for alpha in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                anchored.AnchoredZoneMLPPolicy(self.meta, None, self.root, alpha=alpha)
        self.config["pump_fix"] = True
        self.write_config()
        with self.assertRaisesRegex(ValueError, "fixed"):
            anchored.load_bundle(self.root)
        self.config["pump_fix"] = False
        self.write_config()
        with (self.root / "zone_mlp_residual.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "hash"):
            anchored.load_bundle(self.root)

    def test_single_lucky_scenario_does_not_pass_gate(self):
        rows = []
        for i, (building, weather) in enumerate(HOLDOUT_PAIRS):
            for key in SETTINGS:
                score = .1 if key == "ridge_reference" else (.001 if i == 0 else .101)
                rows.append(dict(building=building, weather=weather, policy=key,
                                 total_steps=8640, action_calls=8640, prediction_steps=8640,
                                 fallback_steps=0, score=score))
        _, _, report = summarize(rows, HOLDOUT_PAIRS, 8640)
        self.assertEqual(report["status"], "complete_holdout_10")
        for comparison in report["comparisons"].values():
            self.assertGreater(comparison["relative_improvement"], .05)
            self.assertFalse(comparison["passes_development_gate"])
        for row in rows:
            if row["policy"] != "ridge_reference":
                row["score"] = .09
        _, _, report = summarize(rows, HOLDOUT_PAIRS, 8640)
        self.assertTrue(report["comparisons"]["mlp_alpha025"]["passes_development_gate"])
        # Same synthetic scores at smoke horizon can never qualify.
        for row in rows:
            row.update(total_steps=288, action_calls=288, prediction_steps=288)
        _, _, report = summarize(rows, HOLDOUT_PAIRS, 288)
        self.assertFalse(report["comparisons"]["mlp_alpha025"]["passes_development_gate"])

    def test_sampled_training_features_do_not_see_validation_future(self):
        ridge = RidgeModel.load(self.root / "zone_ridge.npz")
        obs = np.tile(self.obs, (1080, 1))
        episode = {"metadata": {"building_metadata": self.meta}, "observations": obs,
                   "continuous_actions": np.zeros((8640, self.meta["n_continuous_action"]), dtype=np.float32)}
        fit, valid = sampled_episode(episode, ridge)
        self.assertEqual(fit[0].shape, (3312 * 3, 26))
        self.assertEqual(valid[0].shape, (864 * 3, 26))
        # The entire last 20% changes, but neither fit features nor fit labels may change.
        episode["observations"] = obs.copy()
        temp_index = self.meta["observation_field_names"].index("VAV_1_zone_air_temperature_sensor")
        episode["observations"][6912:, temp_index] += 2
        episode["continuous_actions"][6912:] = 1
        changed_fit, _ = sampled_episode(episode, ridge)
        for before, after in zip(fit, changed_fit):
            np.testing.assert_array_equal(before, after)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is an optional training dependency")
    def test_tiny_torch_training_exports_portable_correction(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(96, 26)).astype(np.float32)
        y = np.clip(x[:, :2] * .1, -1, 1)
        model, info = train_mlp_torch(x[:64], y[:64], x[64:], y[64:], hidden_dim=8,
                                     num_blocks=1, epochs=2, batch_size=16, device="cpu",
                                     output_penalty=.1, zero_init_output=True)
        model.save(self.root / "trained.npz")
        loaded = MLPNumpyModel.load(self.root / "trained.npz")
        np.testing.assert_array_equal(model.predict(x), loaded.predict(x))
        self.assertTrue(np.isfinite(loaded.predict(x)).all())
        self.assertTrue(info["zero_init_output"])
        self.assertEqual(info["output_penalty"], .1)


if __name__ == "__main__":
    unittest.main()
