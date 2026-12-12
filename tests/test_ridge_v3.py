"""Unit tests for Ridge V3: `zone-v2` features and Reward-Weighted Ridge."""

from __future__ import annotations

import builtins
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import build_submission_policy
from smart_buildings.learning.plant_tuning import HybridZonePlantPolicy, PLANT_PRESETS
from smart_buildings.learning.zone_baseline import (
    FEATURE_NAMES_V1,
    FEATURE_NAMES_V2,
    LearnedZonePolicy,
    RidgeModel,
    ZoneFeatureEncoder,
    compute_reward_weights,
)

DAMPER = "supply_air_damper_percentage_command"
REHEAT = "reheat_valve_percentage_command"


def make_two_ahu_metadata() -> dict:
    """Fixture with 3 zones split across 2 AHUs: ahu_1 -> (VAV_1, VAV_2), ahu_2 -> (VAV_3)."""
    fields: list[str] = []
    for idx in range(1, 4):
        fields.extend([
            f"VAV_{idx}_zone_air_temperature_sensor",
            f"VAV_{idx}_zone_air_heating_temperature_setpoint_sensor",
            f"VAV_{idx}_zone_air_cooling_temperature_setpoint_sensor",
            f"VAV_{idx}_{DAMPER}",
            f"VAV_{idx}_{REHEAT}",
            f"VAV_{idx}_supply_air_flowrate_setpoint",
        ])
    for ahu_id in ("ahu_1", "ahu_2"):
        fields.extend([
            f"ahs_{ahu_id}_outside_air_temperature_sensor",
            f"ahs_{ahu_id}_supply_air_temperature_sensor",
            f"ahs_{ahu_id}_supervisor_run_command",
        ])
    fields.extend([
        "comfort_mode_now",
        "comfort_mode_soon",
        "num_occupants",
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
    ])

    return {
        "observation_field_names": fields,
        "zone_action_indices": {
            f"VAV_{idx}": {DAMPER: 8 + 2 * (idx - 1), REHEAT: 9 + 2 * (idx - 1)}
            for idx in range(1, 4)
        },
        "n_continuous_action": 14,
        "n_discrete_action": 3,
        "ahu_zone_assignments": {
            "ahu_1": ["room_1", "room_2"],
            "ahu_2": ["room_3"],
        },
        "temp_indices": [0, 4],
        "pressure_indices": [1, 5, 7],
        "recirculation_indices": [2, 6],
        "water_indices": [3],
        "zone_temp_indices": [0, 6, 12],
        "comfort_temp_window": (294.15, 297.15),
        "eco_temp_window": (289.15, 300.15),
        "morning_start_hour": 7,
        "evening_start_hour": 19,
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "outside_air_temperature_sensor": {"sample_mean": 290.0, "sample_std": 10.0},
            "supply_air_temperature_sensor": {"sample_mean": 290.0, "sample_std": 5.0},
        },
        "action_normalization_metadata": {},
    }


def make_varying_observations(meta: dict, steps: int = 12) -> np.ndarray:
    rng = np.random.default_rng(123)
    obs = np.zeros((steps, len(meta["observation_field_names"])), dtype=np.float32)
    for col, name in enumerate(meta["observation_field_names"]):
        if name.endswith("zone_air_temperature_sensor"):
            obs[:, col] = rng.normal(0.0, 0.8, size=steps)
        elif name.endswith("heating_temperature_setpoint_sensor"):
            obs[:, col] = 294.15
        elif name.endswith("cooling_temperature_setpoint_sensor"):
            obs[:, col] = 297.15
        elif name.endswith(DAMPER) or name.endswith(REHEAT):
            obs[:, col] = rng.uniform(-1.0, 1.0, size=steps)
        elif name.endswith("supply_air_temperature_sensor"):
            obs[:, col] = rng.normal(0.2, 0.5, size=steps)
        elif name in ("hod_cos_000", "dow_cos_000"):
            obs[:, col] = 1.0
    return obs


class RidgeV3Tests(unittest.TestCase):
    def test_zone_v2_batch_and_online_step_match_and_reset_clears_delta(self) -> None:
        meta = make_two_ahu_metadata()
        obs = make_varying_observations(meta, steps=12)

        enc_batch = ZoneFeatureEncoder(meta, feature_version="zone-v2")
        batch_features = enc_batch.transform(obs)
        self.assertEqual(batch_features.shape, (12, 3, len(FEATURE_NAMES_V2)))

        # First step delta_T must be strictly zero
        delta_idx = FEATURE_NAMES_V2.index("zone_temp_delta_k")
        np.testing.assert_array_equal(batch_features[0, :, delta_idx], np.zeros(3))

        # Step-by-step online transform must match batch transform bit-for-bit
        enc_online = ZoneFeatureEncoder(meta, feature_version="zone-v2")
        online_steps = np.stack([enc_online.transform_step(row) for row in obs], axis=0)
        np.testing.assert_allclose(online_steps, batch_features, rtol=0.0, atol=1e-12)

        # After reset(), the next episode starts cleanly with zero delta_T again
        enc_online.reset()
        first_after_reset = enc_online.transform_step(obs[5])
        np.testing.assert_array_equal(first_after_reset[:, delta_idx], np.zeros(3))

    def test_zone_v2_ahu_context_isolates_separate_ahu_groups(self) -> None:
        meta = make_two_ahu_metadata()
        obs = make_varying_observations(meta, steps=1)
        lookup = {n: i for i, n in enumerate(meta["observation_field_names"])}

        # VAV_1: 290 K (4.15 K below heating=294.15), VAV_2: 300 K (2.85 K above cooling=297.15)
        # VAV_3 (on separate ahu_2): 295.5 K (0 K error inside band)
        obs[0, lookup["VAV_1_zone_air_temperature_sensor"]] = (290.0 - 295.0) / 5.0
        obs[0, lookup["VAV_2_zone_air_temperature_sensor"]] = (300.0 - 295.0) / 5.0
        obs[0, lookup["VAV_3_zone_air_temperature_sensor"]] = (295.5 - 295.0) / 5.0

        enc = ZoneFeatureEncoder(meta, feature_version="zone-v2")
        feat = enc.transform(obs)[0]

        i_max_below = FEATURE_NAMES_V2.index("ahu_max_below_heating_k")
        i_max_above = FEATURE_NAMES_V2.index("ahu_max_above_cooling_k")
        i_mean_err = FEATURE_NAMES_V2.index("ahu_mean_band_error_k")
        i_below_sq = FEATURE_NAMES_V2.index("below_heating_sq")

        # ahu_1 zones (0 and 1) share the same AHU summary; ahu_2 zone (2) is isolated
        self.assertAlmostEqual(feat[0, i_max_below], 4.15, places=4)
        self.assertAlmostEqual(feat[1, i_max_below], 4.15, places=4)
        self.assertAlmostEqual(feat[2, i_max_below], 0.0, places=4)

        self.assertAlmostEqual(feat[0, i_max_above], 2.85, places=4)
        self.assertAlmostEqual(feat[2, i_max_above], 0.0, places=4)

        expected_mean_ahu1 = (4.15 - 2.85) / 2.0
        self.assertAlmostEqual(feat[0, i_mean_err], expected_mean_ahu1, places=4)
        self.assertAlmostEqual(feat[2, i_mean_err], 0.0, places=4)
        self.assertAlmostEqual(feat[0, i_below_sq], 4.15 ** 2, places=3)

    def test_reward_weights_and_weighted_ridge_downweight_bad_teacher_steps(self) -> None:
        rewards = np.array([-0.01, -0.02, -0.80, -1.50])
        w_none = compute_reward_weights(rewards, mode="none", strength=3.0)
        np.testing.assert_array_equal(w_none, np.ones(4))

        w_exp = compute_reward_weights(rewards, mode="exp", strength=3.0, min_weight=0.05)
        w_inv = compute_reward_weights(rewards, mode="inv", strength=3.0, min_weight=0.05)
        self.assertAlmostEqual(float(w_exp.mean()), 1.0, places=12)
        self.assertAlmostEqual(float(w_inv.mean()), 1.0, places=12)
        self.assertGreater(w_exp[0], w_exp[2])
        self.assertGreater(w_exp[2], w_exp[3])

        # Uniform sample_weight matches unweighted Ridge exactly
        rng = np.random.default_rng(99)
        x = rng.normal(size=(80, len(FEATURE_NAMES_V2)))
        # Good rows follow y = +0.5, corrupted/bad-reward rows follow y = -0.9
        y = np.full((80, 2), 0.5)
        bad_mask = np.arange(80) >= 60
        y[bad_mask] = -0.9
        x[bad_mask, 0] += 2.0

        m_unweighted = RidgeModel.fit(x, y, alpha=1.0, feature_version="zone-v2")
        m_ones = RidgeModel.fit(
            x, y, alpha=1.0, feature_version="zone-v2", sample_weight=np.ones(80)
        )
        np.testing.assert_allclose(m_ones.coef, m_unweighted.coef, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(m_ones.y_mean, m_unweighted.y_mean, rtol=1e-12, atol=1e-12)

        row_rewards = np.where(bad_mask, -2.0, -0.01)
        weights = compute_reward_weights(row_rewards, mode="exp", strength=4.0, min_weight=0.02)
        m_weighted = RidgeModel.fit(
            x, y, alpha=1.0, feature_version="zone-v2", sample_weight=weights
        )
        probe = x[~bad_mask]
        err_unweighted = np.abs(m_unweighted.predict(probe) - 0.5).mean()
        err_weighted = np.abs(m_weighted.predict(probe) - 0.5).mean()
        self.assertLess(err_weighted, err_unweighted)

    def test_zone_v2_model_persists_and_runs_in_standalone_submission_and_plant_tuning(self) -> None:
        meta = make_two_ahu_metadata()
        obs = make_varying_observations(meta, steps=8)
        enc = ZoneFeatureEncoder(meta, feature_version="zone-v2")
        x = enc.transform(obs).reshape(-1, len(FEATURE_NAMES_V2))
        rng = np.random.default_rng(7)
        y = rng.uniform(-0.7, 0.7, size=(len(x), 2))
        model = RidgeModel.fit(x, y, alpha=1.0, feature_version="zone-v2")

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "zone_ridge.npz"
            model.save(model_path)
            reloaded = RidgeModel.load(model_path)
            self.assertEqual(reloaded.feature_version, "zone-v2")
            self.assertEqual(reloaded.feature_names, FEATURE_NAMES_V2)

            # Verify LearnedZonePolicy, HybridZonePlantPolicy, and pure-NumPy StandaloneRidgePolicy
            learned = LearnedZonePolicy(meta, None, model_path=model_path)
            hybrid = HybridZonePlantPolicy(
                meta, None, model_path=model_path, plant_config=PLANT_PRESETS["sensor_band_worst_zone"]
            )
            source = build_submission_policy.build_submission_policy_source(
                plant_config=PLANT_PRESETS["sensor_band_worst_zone"],
                expected_model_sha256=None,
            )
            real_import = builtins.__import__

            def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "smart_buildings" or name.startswith("smart_buildings."):
                    raise ImportError(f"Blocked package import in standalone mode: {name}")
                return real_import(name, globals, locals, fromlist, level)

            ns: dict = {"__name__": "standalone_v3_test"}
            builtins.__import__ = guarded_import
            try:
                exec(compile(source, "04_submission_v3.py", "exec"), ns)
                standalone = ns["StandaloneRidgePolicy"](
                    meta, None, model_path=model_path, expected_sha256=None
                )
            finally:
                builtins.__import__ = real_import

            for step_obs in obs:
                a_learned = learned.get_action(step_obs)
                a_hybrid = hybrid.get_action(step_obs)
                a_sub = standalone.get_action(step_obs)
                np.testing.assert_array_equal(
                    a_sub["continuous_action"], a_hybrid["continuous_action"]
                )
                np.testing.assert_array_equal(
                    a_sub["discrete_action"], a_hybrid["discrete_action"]
                )
                self.assertEqual(a_learned["continuous_action"].shape, (14,))
            self.assertEqual(standalone.fallback_steps, 0)
            self.assertEqual(hybrid.fallback_steps, 0)
            self.assertEqual(learned.fallback_steps, 0)

    def test_notebook_03_executes_both_v1_and_v2_with_reward_weighting(self) -> None:
        from tests.test_adaptive_ridge import write_adaptive_rollout_fixture

        notebook_path = Path(__file__).resolve().parents[1] / "notebooks/ridge/01_ridge_zone/03_train_baseline.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_adaptive_rollout_fixture(
                root / "input/collection", steps=10, policy_key="pid_water"
            )
            for exp_id, feat_ver, weight_mode, expected_cols in [
                ("exp-v1-none", "zone-v1", "none", len(FEATURE_NAMES_V1)),
                ("exp-v2-exp", "zone-v2", "exp", len(FEATURE_NAMES_V2)),
            ]:
                scope: dict = {}
                with contextlib.redirect_stdout(io.StringIO()):
                    for cell in notebook["cells"]:
                        if cell["cell_type"] != "code":
                            continue
                        exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
                        if cell["id"] == "parameters":
                            scope.update(
                                INPUT_ROOT=root / "input",
                                WORK_ROOT=root / "output",
                                OUTPUT_DIR=root / "output" / exp_id,
                                EXPERIMENT_ID=exp_id,
                                FEATURE_VERSION=feat_ver,
                                REWARD_WEIGHT_MODE=weight_mode,
                                REWARD_WEIGHT_STRENGTH=3.0,
                                EXPECTED_SOURCE_COMMIT="a" * 40,
                                EXPECTED_EPISODE_STEPS=10,
                                PURGE_STEPS=2,
                            )
                report = json.loads((root / "output" / exp_id / "training_report.json").read_text())
                self.assertEqual(report["configuration"]["feature_version"], feat_ver)
                self.assertEqual(report["configuration"]["reward_weight_mode"], weight_mode)
                loaded = RidgeModel.load(root / "output" / exp_id / "zone_ridge.npz")
                self.assertEqual(loaded.feature_version, feat_ver)
                self.assertEqual(loaded.coef.shape, (expected_cols, 2))


if __name__ == "__main__":
    unittest.main()
