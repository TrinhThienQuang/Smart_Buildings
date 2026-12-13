"""Unit tests for Adaptive Boosting V3 (Frozen AdaptivePlant + 20-scenario Pure-NumPy GBDT)."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from smart_buildings.learning.adaptive_boosting_v3 import (
    CompiledZoneForestV3,
    DISTILLATION_COLLECTION_SCHEMA,
    FEATURE_NAMES_V3_PHYS,
    FEATURE_VERSION_V3,
    FROZEN_TEACHER_CONFIG_SHA256,
    FROZEN_TEACHER_POLICY_SHA256,
    PhysicalZoneFeatureEncoderV3,
    TEACHER_POLICY_KEY,
    build_adaptive_boosting_v3_policy_class,
    build_v3_dataset_from_rollouts,
    evaluate_v3_gates,
    load_frozen_adaptive_teacher,
    sha256_file,
)
from smart_buildings.learning.adaptive_contextual import AdaptivePlantConfig, AdaptivePlantPolicy

ROOT = Path(__file__).resolve().parents[1]


def _make_fake_metadata() -> dict:
    zones = ["VAV_1", "VAV_2", "VAV_3"]
    fields = [
        "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
        "comfort_mode_now", "comfort_mode_soon", "num_occupants",
        "ahs_ahu_1_outside_air_temperature_sensor",
        "ahs_ahu_1_supply_air_temperature_sensor",
        "ahs_ahu_1_supervisor_run_command",
        "ahs_ahu_2_outside_air_temperature_sensor",
        "ahs_ahu_2_supply_air_temperature_sensor",
        "ahs_ahu_2_supervisor_run_command",
    ]
    for z in zones:
        fields.extend([
            f"{z}_zone_air_temperature_sensor",
            f"{z}_zone_air_heating_temperature_setpoint_sensor",
            f"{z}_zone_air_cooling_temperature_setpoint_sensor",
            f"{z}_supply_air_damper_percentage_command",
            f"{z}_reheat_valve_percentage_command",
            f"{z}_supply_air_flowrate_setpoint",
        ])
    return {
        "comfort_temp_window": (294.15, 296.15),
        "eco_temp_window": (288.15, 302.15),
        "morning_start_hour": 7,
        "evening_start_hour": 19,
        "n_discrete_action": 3,
        "n_continuous_action": 14,
        "temp_indices": [0, 3],
        "pressure_indices": [1, 4, 7],
        "recirculation_indices": [2, 5],
        "water_indices": [6],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 8, "reheat_valve_percentage_command": 9},
            "VAV_2": {"supply_air_damper_percentage_command": 10, "reheat_valve_percentage_command": 11},
            "VAV_3": {"supply_air_damper_percentage_command": 12, "reheat_valve_percentage_command": 13},
        },
        "observation_field_names": fields,
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"], "ahu_2": ["room_3"]},
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "outside_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 10.0},
            "supply_air_temperature_sensor": {"sample_mean": 290.0, "sample_std": 5.0},
        },
    }


def _make_obs(
    meta: dict,
    *,
    zone_temps_k: tuple[float, float, float],
    oat_k: float,
    sat_k: float = 292.0,
    comfort_now: float = 1.0,
    comfort_soon: float = 1.0,
) -> np.ndarray:
    idx = {n: i for i, n in enumerate(meta["observation_field_names"])}
    obs = np.zeros(len(idx), dtype=np.float64)
    obs[idx["hod_cos_000"]] = -1.0
    obs[idx["dow_sin_000"]] = 0.5
    obs[idx["dow_cos_000"]] = 0.5
    obs[idx["comfort_mode_now"]] = comfort_now
    obs[idx["comfort_mode_soon"]] = comfort_soon
    obs[idx["num_occupants"]] = -0.9
    for ahu in ("ahu_1", "ahu_2"):
        obs[idx[f"ahs_{ahu}_outside_air_temperature_sensor"]] = oat_k
        obs[idx[f"ahs_{ahu}_supply_air_temperature_sensor"]] = sat_k
        obs[idx[f"ahs_{ahu}_supervisor_run_command"]] = 1.0
    for z, tk in zip(("VAV_1", "VAV_2", "VAV_3"), zone_temps_k):
        obs[idx[f"{z}_zone_air_temperature_sensor"]] = (tk - 295.0) / 5.0
        obs[idx[f"{z}_zone_air_heating_temperature_setpoint_sensor"]] = 294.15
        obs[idx[f"{z}_zone_air_cooling_temperature_setpoint_sensor"]] = 296.15
        obs[idx[f"{z}_reheat_valve_percentage_command"]] = -1.0
        obs[idx[f"{z}_supply_air_flowrate_setpoint"]] = 0.5
    return obs


def _make_dummy_v3_forest(value: float = 0.6) -> CompiledZoneForestV3:
    f0 = {
        "base_score": 0.0,
        "max_depth": 1,
        "roots": np.array([0], dtype=np.int32),
        "feature_idx": np.array([0, 0, 0], dtype=np.int32),
        "threshold": np.array([22.0, 0.0, 0.0], dtype=np.float64),
        "left": np.array([1, 1, 2], dtype=np.int32),
        "right": np.array([2, 1, 2], dtype=np.int32),
        "value": np.array([0.0, value, -value], dtype=np.float64),
    }
    f1 = {
        "base_score": 0.0,
        "max_depth": 1,
        "roots": np.array([0], dtype=np.int32),
        "feature_idx": np.array([3, 0, 0], dtype=np.int32),
        "threshold": np.array([0.5, 0.0, 0.0], dtype=np.float64),
        "left": np.array([1, 1, 2], dtype=np.int32),
        "right": np.array([2, 1, 2], dtype=np.int32),
        "value": np.array([0.0, -value, value], dtype=np.float64),
    }
    return CompiledZoneForestV3(feature_version=FEATURE_VERSION_V3, forests=(f0, f1), backend="lightgbm")


def _make_mock_teacher_bundle() -> dict:
    class _Mod:
        pass

    mod = _Mod()
    mod.AdaptivePlantPolicy = AdaptivePlantPolicy
    mod.AdaptivePlantConfig = AdaptivePlantConfig
    cfg = AdaptivePlantConfig.team_v1()
    return {
        "module": mod,
        "config": cfg,
        "config_sha256": FROZEN_TEACHER_CONFIG_SHA256,
        "policy_sha256": FROZEN_TEACHER_POLICY_SHA256,
    }


class AdaptiveBoostingV3Tests(unittest.TestCase):
    def test_physical_kelvin_and_online_batch_parity(self) -> None:
        meta = _make_fake_metadata()
        seq = np.stack([
            _make_obs(meta, zone_temps_k=(291.0 + 0.3 * t, 294.0 + 0.2 * t, 297.0 - 0.1 * t), oat_k=260.0 + t, sat_k=292.0)
            for t in range(10)
        ])
        enc_batch = PhysicalZoneFeatureEncoderV3(meta)
        batch = enc_batch.transform_episode(seq)
        self.assertEqual(batch.shape, (10, 3, len(FEATURE_NAMES_V3_PHYS)))

        # Verify OAT and SAT are in true physical Celsius (~ -13.15C and +18.85C), NOT ~2972C!
        oat_idx = FEATURE_NAMES_V3_PHYS.index("outdoor_temperature_c")
        sat_idx = FEATURE_NAMES_V3_PHYS.index("supply_temperature_c")
        self.assertAlmostEqual(float(batch[0, 0, oat_idx]), 260.0 - 273.15, places=5)
        self.assertAlmostEqual(float(batch[0, 0, sat_idx]), 292.0 - 273.15, places=5)

        # Verify strict online vs batch parity across 10 steps (including 6-step lag deltas)
        enc_online = PhysicalZoneFeatureEncoderV3(meta)
        online = np.stack([enc_online.transform_step(o) for o in seq])
        np.testing.assert_allclose(online, batch, atol=1e-12)

        # Verify reset clears history so re-running matches step 0 again
        enc_online.reset()
        np.testing.assert_allclose(enc_online.transform_step(seq[0]), batch[0], atol=1e-12)

    def test_compiled_forest_save_load_and_direct_cold_gated_policies(self) -> None:
        meta = _make_fake_metadata()
        teacher = _make_mock_teacher_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "zone_boosting_lgbm.npz"
            model = _make_dummy_v3_forest(value=0.65)
            model.save(model_path)
            reloaded = CompiledZoneForestV3.load(model_path)
            probe = np.zeros((4, len(FEATURE_NAMES_V3_PHYS)), dtype=np.float64)
            np.testing.assert_array_equal(model.predict(probe), reloaded.predict(probe))

            # 1. Teacher-only matches AdaptivePlantPolicy bit-for-bit
            cls_ref = build_adaptive_boosting_v3_policy_class(teacher, model_path=None, policy_name="ref")
            cls_dir = build_adaptive_boosting_v3_policy_class(
                teacher, model_path=model_path, expected_model_sha256=sha256_file(model_path),
                boosting_mode="direct", policy_name="dir",
            )
            cls_cold = build_adaptive_boosting_v3_policy_class(
                teacher, model_path=model_path, boosting_mode="cold_gated", policy_name="cold",
            )

            p_raw = AdaptivePlantPolicy(meta, None, config=teacher["config"])
            p_ref = cls_ref(meta, None)
            p_dir = cls_dir(meta, None)
            p_cold = cls_cold(meta, None)

            obs_hot = _make_obs(meta, zone_temps_k=(297.5, 297.0, 296.8), oat_k=315.0)
            a_raw = p_raw.get_action(obs_hot)
            a_ref = p_ref.get_action(obs_hot)
            a_dir = p_dir.get_action(obs_hot)
            a_cold = p_cold.get_action(obs_hot)

            np.testing.assert_array_equal(a_raw["continuous_action"], a_ref["continuous_action"])
            np.testing.assert_array_equal(a_raw["discrete_action"], a_ref["discrete_action"])
            self.assertEqual(p_ref.tree_active_steps, 0)

            # Direct keeps plant slots (0..7) and discrete 100% frozen, modifies zones (8..13)
            np.testing.assert_array_equal(a_raw["continuous_action"][:8], a_dir["continuous_action"][:8])
            np.testing.assert_array_equal(a_raw["discrete_action"], a_dir["discrete_action"])
            self.assertEqual(p_dir.tree_active_steps, 1)

            # Cold-gated does NOT activate in hot weather (tree_active_steps == 0)
            np.testing.assert_array_equal(a_raw["continuous_action"], a_cold["continuous_action"])
            self.assertEqual(p_cold.tree_active_steps, 0)

            # Cold-gated activates in deep cold (-18C = 255K) under sustained heating
            p_cold2 = cls_cold(meta, None)
            p_ref2 = cls_ref(meta, None)
            obs_cold = _make_obs(meta, zone_temps_k=(290.0, 290.0, 290.0), oat_k=255.0)
            for _ in range(5):
                p_ref2.get_action(obs_cold)
                p_cold2.get_action(obs_cold)
            self.assertGreater(p_cold2.tree_active_steps, 0)

    def test_rollout_loader_smoke_and_leakage_guard(self) -> None:
        meta = _make_fake_metadata()
        steps = 288
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep_dir = root / "building_train_1" / "atlanta_2" / TEACHER_POLICY_KEY
            ep_dir.mkdir(parents=True)
            obs = np.stack([_make_obs(meta, zone_temps_k=(294.5, 295.0, 295.5), oat_k=290.0) for _ in range(steps)]).astype(np.float32)
            cont = np.zeros((steps, meta["n_continuous_action"]), dtype=np.float32)
            rew = np.full(steps, -0.01, dtype=np.float64)
            np.savez_compressed(ep_dir / "rollout.npz", observations=obs, continuous_actions=cont, rewards=rew)
            (ep_dir / "rollout_metadata.json").write_text(json.dumps({
                "schema_version": 1,
                "building": "building_train_1",
                "weather": "atlanta_2",
                "policy_key": TEACHER_POLICY_KEY,
                "num_steps": steps,
                "requested_steps": steps,
                "building_metadata": meta,
            }), encoding="utf-8")
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps({"ok": True}), encoding="utf-8")
            report = {
                "schema": DISTILLATION_COLLECTION_SCHEMA,
                "status": "smoke_only",
                "steps": steps,
                "manifest_sha256": sha256_file(manifest_path),
                "teacher_config_sha256": FROZEN_TEACHER_CONFIG_SHA256,
                "teacher_source_sha256": FROZEN_TEACHER_POLICY_SHA256,
                "episodes": [{
                    "building": "building_train_1",
                    "weather": "atlanta_2",
                    "steps": steps,
                    "relative_directory": f"building_train_1/atlanta_2/{TEACHER_POLICY_KEY}",
                    "files": {
                        "rollout.npz": sha256_file(ep_dir / "rollout.npz"),
                        "rollout_metadata.json": sha256_file(ep_dir / "rollout_metadata.json"),
                    },
                }],
            }
            (root / "distillation_collection.json").write_text(json.dumps(report), encoding="utf-8")

            xf, yf, xv, yv, logs = build_v3_dataset_from_rollouts(root, smoke=True, stride=2)
            self.assertEqual(xf.shape[1], len(FEATURE_NAMES_V3_PHYS))
            self.assertEqual(yf.shape[1], 2)
            self.assertGreater(len(xf), 0)
            self.assertGreater(len(xv), 0)
            self.assertEqual(len(logs), 1)

            # Leakage guard must reject building_train_7
            report["episodes"][0]["building"] = "building_train_7"
            (root / "distillation_collection.json").write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_v3_dataset_from_rollouts(root, smoke=True)

    def test_v3_gates_and_notebooks_zero_ml_imports_in_nb20(self) -> None:
        ref = {f"s{i}": 0.020 for i in range(10)}
        better = {f"s{i}": 0.019 for i in range(10)}
        one_lucky = {f"s{i}": (0.001 if i == 0 else 0.021) for i in range(10)}
        g_good = evaluate_v3_gates(better, ref)
        g_lucky = evaluate_v3_gates(one_lucky, ref)
        self.assertTrue(g_good["passes_retention_gate"])
        self.assertTrue(g_good["passes_improvement_gate"])
        self.assertFalse(g_lucky["passes_improvement_gate"])

        for nb_name in (
            "notebooks/boosting/18_train_adaptive_boosting_v3.ipynb",
            "notebooks/boosting/19_validate_adaptive_boosting_v3.ipynb",
            "notebooks/boosting/20_submission_adaptive_boosting_v3.ipynb",
        ):
            nb = json.loads((ROOT / nb_name).read_text(encoding="utf-8"))
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]))

        nb20 = json.loads((ROOT / "notebooks/boosting/20_submission_adaptive_boosting_v3.ipynb").read_text(encoding="utf-8"))
        imported: set[str] = set()
        for cell in nb20["cells"]:
            if cell["cell_type"] == "code":
                for node in ast.walk(ast.parse("".join(cell["source"]))):
                    if isinstance(node, ast.Import):
                        imported.update(a.name.split(".")[0] for a in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imported.add(node.module.split(".")[0])
        self.assertNotIn("sklearn", imported)
        self.assertNotIn("lightgbm", imported)
        self.assertNotIn("torch", imported)


if __name__ == "__main__":
    unittest.main()
