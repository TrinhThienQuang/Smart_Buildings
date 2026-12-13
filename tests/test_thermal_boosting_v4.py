"""Unit tests for Thermal Boosting V4 (Gen-3 FastThermalLoadPolicy + Pure-NumPy Residual GBDT)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from smart_buildings.learning.thermal_boosting_v4 import (
    CompiledResidualForestV4,
    FEATURE_NAMES_V4_THERMAL,
    FEATURE_VERSION_V4,
    FastThermalLoadPolicy,
    THERMAL_TEACHER_CONFIG,
    THERMAL_TEACHER_CONFIG_SHA256,
    THERMAL_TEACHER_POLICY_KEY,
    ThermalBoostingV5Config,
    ThermalZoneFeatureEncoderV4,
    build_thermal_boosting_v4_policy_class,
    build_thermal_boosting_v5_policy_class,
    build_v4_residual_dataset_from_rollouts,
    canonical_config_sha256,
    decode_occupant_count,
    evaluate_v4_gates,
    save_verified_thermal_teacher_config,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_fake_metadata() -> dict:
    # Deliberately assign VAV_10 to ahu_1 and VAV_2 to ahu_2 so policy zone order
    # (VAV_10, VAV_1, VAV_2) differs from lexicographical encoder zone order (VAV_1, VAV_10, VAV_2).
    zones = ["VAV_1", "VAV_10", "VAV_2"]
    fields = [
        "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
        "comfort_mode_now", "comfort_mode_soon", "num_occupants",
        "hws_supply_water_temperature_sensor",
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
            "VAV_10": {"supply_air_damper_percentage_command": 12, "reheat_valve_percentage_command": 13},
        },
        "observation_field_names": fields,
        "ahu_zone_assignments": {"ahu_1": ["room_10", "room_1"], "ahu_2": ["room_2"]},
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
    tw_k: float = 312.0,
    occ_count: float = 10.0,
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
    obs[idx["num_occupants"]] = (occ_count - 125.0) / 126.0
    obs[idx["hws_supply_water_temperature_sensor"]] = tw_k
    for ahu in ("ahu_1", "ahu_2"):
        obs[idx[f"ahs_{ahu}_outside_air_temperature_sensor"]] = oat_k
        obs[idx[f"ahs_{ahu}_supply_air_temperature_sensor"]] = sat_k
        obs[idx[f"ahs_{ahu}_supervisor_run_command"]] = 1.0
    for z, tk in zip(("VAV_1", "VAV_10", "VAV_2"), zone_temps_k):
        obs[idx[f"{z}_zone_air_temperature_sensor"]] = (tk - 295.0) / 5.0
        obs[idx[f"{z}_zone_air_heating_temperature_setpoint_sensor"]] = 294.15
        obs[idx[f"{z}_zone_air_cooling_temperature_setpoint_sensor"]] = 296.15
        obs[idx[f"{z}_reheat_valve_percentage_command"]] = -1.0
        obs[idx[f"{z}_supply_air_flowrate_setpoint"]] = 0.5
    return obs


def _make_dummy_v4_forest(value: float = 0.45, max_delta_k: float = 0.75) -> CompiledResidualForestV4:
    forest = {
        "base_score": 0.0,
        "max_depth": 1,
        "roots": np.array([0], dtype=np.int32),
        "feature_idx": np.array([0, 0, 0], dtype=np.int32),
        "threshold": np.array([22.0, 0.0, 0.0], dtype=np.float64),
        "left": np.array([1, 1, 2], dtype=np.int32),
        "right": np.array([2, 1, 2], dtype=np.int32),
        "value": np.array([0.0, value, -value], dtype=np.float64),
    }
    return CompiledResidualForestV4(
        feature_version=FEATURE_VERSION_V4,
        forest=forest,
        backend="lightgbm",
        objective="huber",
        max_delta_k=max_delta_k,
        min_model_updates=12,
    )


class ThermalBoostingV4Tests(unittest.TestCase):
    def test_teacher_config_sha256_matches_frozen_gen3(self) -> None:
        self.assertEqual(canonical_config_sha256(THERMAL_TEACHER_CONFIG), THERMAL_TEACHER_CONFIG_SHA256)

    def test_physical_kelvin_occupancy_dynamics_and_online_batch_parity(self) -> None:
        meta = _make_fake_metadata()
        occ_seq = [0.0, 0.0, 4.0, 10.0, 20.0, 30.0, 45.0, 45.0, 20.0, 5.0]
        seq = np.stack([
            _make_obs(
                meta,
                zone_temps_k=(291.0 + 0.3 * t, 294.0 + 0.2 * t, 297.0 - 0.1 * t),
                oat_k=260.0 + t,
                sat_k=292.0,
                occ_count=occ_seq[t],
            )
            for t in range(len(occ_seq))
        ])

        enc_batch = ThermalZoneFeatureEncoderV4(meta)
        batch = enc_batch.transform_episode(seq)
        self.assertEqual(batch.shape, (len(occ_seq), 3, len(FEATURE_NAMES_V4_THERMAL)))
        self.assertEqual(len(FEATURE_NAMES_V4_THERMAL), 30)

        # Verify physical Celsius sanity for OAT and SAT (NOT ~2953C!)
        oat_idx = FEATURE_NAMES_V4_THERMAL.index("outdoor_temperature_c")
        sat_idx = FEATURE_NAMES_V4_THERMAL.index("supply_temperature_c")
        self.assertAlmostEqual(float(batch[0, 0, oat_idx]), 260.0 - 273.15, places=5)
        self.assertAlmostEqual(float(batch[0, 0, sat_idx]), 292.0 - 273.15, places=5)

        # Verify occupancy-dynamics features
        occ_idx = FEATURE_NAMES_V4_THERMAL.index("est_occupants_norm")
        d1_idx = FEATURE_NAMES_V4_THERMAL.index("delta_occupants_1step")
        d6_idx = FEATURE_NAMES_V4_THERMAL.index("delta_occupants_6step")
        self.assertAlmostEqual(decode_occupant_count((10.0 - 125.0) / 126.0), 10.0, places=6)
        self.assertAlmostEqual(float(batch[0, 0, occ_idx]), 0.0, places=6)
        self.assertAlmostEqual(float(batch[3, 0, occ_idx]), 0.5, places=6)
        self.assertAlmostEqual(float(batch[6, 0, occ_idx]), 2.0, places=6)  # clipped at 2.0 (45/20 = 2.25)
        self.assertAlmostEqual(float(batch[3, 0, d1_idx]), 0.5 - 0.2, places=6)
        self.assertAlmostEqual(float(batch[9, 0, d6_idx]), 0.25 - 0.5, places=6)  # step 9 - step 3

        # Verify strict online vs batch parity across all steps
        enc_online = ThermalZoneFeatureEncoderV4(meta)
        online = np.stack([enc_online.transform_step(o) for o in seq])
        np.testing.assert_allclose(online, batch, atol=1e-12)

        # Verify reset clears all 7-step history buffers
        enc_online.reset()
        np.testing.assert_allclose(enc_online.transform_step(seq[0]), batch[0], atol=1e-12)

    def test_compiled_residual_forest_roundtrip_and_clipping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "thermal_boosting_lgbm_huber.npz"
            model = _make_dummy_v4_forest(value=1.25, max_delta_k=0.75)
            model.save(path)
            reloaded = CompiledResidualForestV4.load(path)

            probe = np.zeros((4, len(FEATURE_NAMES_V4_THERMAL)), dtype=np.float64)
            probe[0, 0] = 20.0  # <= 22 -> +1.25 raw, +0.75 clipped
            probe[1, 0] = 25.0  # >  22 -> -1.25 raw, -0.75 clipped
            np.testing.assert_array_equal(model.predict_raw(probe), reloaded.predict_raw(probe))
            np.testing.assert_array_equal(model.predict(probe), reloaded.predict(probe))
            self.assertAlmostEqual(float(reloaded.predict_raw(probe)[0]), 1.25)
            self.assertAlmostEqual(float(reloaded.predict(probe)[0]), 0.75)
            self.assertAlmostEqual(float(reloaded.predict(probe)[1]), -0.75)
            self.assertAlmostEqual(float(reloaded.predict(probe, max_delta_k=0.50)[0]), 0.50)

    def test_bit_for_bit_parity_when_scale_zero_and_active_residual_injection(self) -> None:
        meta = _make_fake_metadata()
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "thermal_boosting_lgbm_huber.npz"
            _make_dummy_v4_forest(value=1.5, max_delta_k=0.75).save(model_path)
            model_sha = sha256_file(model_path)

            cls_zero = build_thermal_boosting_v4_policy_class(
                model_path=model_path,
                expected_model_sha256=model_sha,
                residual_scale=0.0,
                max_delta_k=0.75,
                policy_name="v4_scale0",
            )
            cls_none = build_thermal_boosting_v4_policy_class(
                model_path=None,
                residual_scale=1.0,
                policy_name="v4_teacher_only",
            )
            cls_active = build_thermal_boosting_v4_policy_class(
                model_path=model_path,
                expected_model_sha256=model_sha,
                residual_scale=1.0,
                max_delta_k=0.75,
                policy_name="v4_active",
            )

            p_raw = FastThermalLoadPolicy(meta, None, config=THERMAL_TEACHER_CONFIG)
            p_zero = cls_zero(meta, None)
            p_none = cls_none(meta, None)
            p_active = cls_active(meta, None)

            # Run 20 steps so RLS crosses min_model_updates=12 (starts updating on step 3 -> 12 updates by step 15)
            for t in range(20):
                obs = _make_obs(
                    meta,
                    zone_temps_k=(293.0 + 0.08 * t, 294.5 + 0.05 * t, 297.2 - 0.04 * t),
                    oat_k=285.0 + 0.2 * t,
                    occ_count=5.0 + t,
                )
                a_raw = p_raw.get_action(obs)
                a_zero = p_zero.get_action(obs)
                a_none = p_none.get_action(obs)
                a_act = p_active.get_action(obs)

                # Scale=0.0 and model=None must match FastThermalLoadPolicy bit-for-bit on every step
                np.testing.assert_array_equal(a_raw["continuous_action"], a_zero["continuous_action"])
                np.testing.assert_array_equal(a_raw["discrete_action"], a_zero["discrete_action"])
                np.testing.assert_array_equal(a_raw["continuous_action"], a_none["continuous_action"])
                np.testing.assert_array_equal(a_raw["discrete_action"], a_none["discrete_action"])

                if p_active.model_updates < 12:
                    np.testing.assert_array_equal(a_raw["continuous_action"], a_act["continuous_action"])

            self.assertEqual(p_zero.tree_active_steps, 0)
            self.assertEqual(p_zero.fallback_steps, 0)
            self.assertEqual(p_none.tree_active_steps, 0)
            self.assertGreater(p_active.model_updates, 12)
            self.assertGreater(p_active.tree_active_steps, 0)
            self.assertEqual(p_active.fallback_steps, 0)
            # Check that free_corrected differed from free by bounded <= 0.75K
            diff = np.abs(p_active.diagnostic["free_corrected"] - p_active.diagnostic["free"])
            self.assertTrue(np.any(diff > 0.1))
            self.assertLessEqual(float(np.max(diff)), 0.75 + 1e-9)

    def test_rollout_loader_valid_mask_and_leakage_guard(self) -> None:
        meta = _make_fake_metadata()
        steps = 288
        enc_zones = tuple(sorted(meta["zone_action_indices"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_verified_thermal_teacher_config(root, THERMAL_TEACHER_CONFIG)
            ep_dir = root / "building_train_1" / "atlanta_2" / THERMAL_TEACHER_POLICY_KEY
            ep_dir.mkdir(parents=True)

            obs = np.stack([
                _make_obs(meta, zone_temps_k=(294.5, 295.0, 295.5), oat_k=290.0, occ_count=float(t % 25))
                for t in range(steps)
            ]).astype(np.float32)
            rew = np.full(steps, -0.01, dtype=np.float64)
            np.savez_compressed(ep_dir / "rollout.npz", observations=obs, rewards=rew)
            (ep_dir / "rollout_metadata.json").write_text(json.dumps({
                "schema_version": 1,
                "building": "building_train_1",
                "weather": "atlanta_2",
                "policy_key": THERMAL_TEACHER_POLICY_KEY,
                "num_steps": steps,
                "teacher_config_sha256": THERMAL_TEACHER_CONFIG_SHA256,
                "building_metadata": meta,
            }), encoding="utf-8")

            r_free = np.full((steps, len(enc_zones)), 0.05, dtype=np.float32)
            valid_mask = np.zeros(steps, dtype=bool)
            valid_mask[15:-2] = True
            np.savez_compressed(
                ep_dir / "thermal_residuals.npz",
                zone_ids=np.array(enc_zones),
                r_free_target=r_free,
                valid_mask=valid_mask,
            )

            report = {
                "policy_key": THERMAL_TEACHER_POLICY_KEY,
                "teacher_config_sha256": THERMAL_TEACHER_CONFIG_SHA256,
                "num_scenarios": 1,
                "steps": steps,
                "seed": 42,
                "episodes": [{"building": "building_train_1", "weather": "atlanta_2", "steps": steps}],
            }
            (root / "collection_report.json").write_text(json.dumps(report), encoding="utf-8")

            xf, yf, xv, yv, logs = build_v4_residual_dataset_from_rollouts(
                root,
                expected_steps=steps,
                require_all_20=False,
                purge_steps=24,
                stride=2,
            )
            self.assertEqual(xf.shape[1], len(FEATURE_NAMES_V4_THERMAL))
            self.assertEqual(yf.ndim, 1)
            self.assertEqual(len(xf), len(yf))
            self.assertEqual(len(xv), len(yv))
            self.assertGreater(len(xf), 0)
            self.assertGreater(len(xv), 0)
            self.assertEqual(len(logs), 1)

            # Leakage guard 1: reject building_train_7 in collection_report.json
            report["episodes"][0]["building"] = "building_train_7"
            (root / "collection_report.json").write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_v4_residual_dataset_from_rollouts(
                    root, expected_steps=steps, require_all_20=False, purge_steps=24
                )

            # Leakage guard 2: reject building_train_8 directory even if report only lists train_1
            report["episodes"][0]["building"] = "building_train_1"
            (root / "collection_report.json").write_text(json.dumps(report), encoding="utf-8")
            (root / "building_train_8").mkdir()
            with self.assertRaises(ValueError):
                build_v4_residual_dataset_from_rollouts(
                    root, expected_steps=steps, require_all_20=False, purge_steps=24
                )

    def test_v4_gates_and_notebooks_zero_ml_imports_in_nb23(self) -> None:
        ref = {f"s{i}": 0.0096 for i in range(10)}
        better = {f"s{i}": 0.0094 for i in range(10)}
        one_lucky = {f"s{i}": (0.001 if i == 0 else 0.0102) for i in range(10)}
        g_good = evaluate_v4_gates(better, ref)
        g_lucky = evaluate_v4_gates(one_lucky, ref)
        self.assertTrue(g_good["passes_retention_gate"])
        self.assertTrue(g_good["passes_improvement_gate"])
        self.assertFalse(g_lucky["passes_improvement_gate"])

        for nb_name in (
            "notebooks/boosting/21_train_thermal_boosting_v4.ipynb",
            "notebooks/boosting/22_validate_thermal_boosting_v4.ipynb",
            "notebooks/boosting/23_submission_thermal_boosting_v4.ipynb",
            "notebooks/boosting/24_ablate_thermal_boosting_v5.ipynb",
            "notebooks/boosting/25_submission_thermal_boosting_v5.ipynb",
            "notebooks/boosting/26_ablate_thermal_boosting_v51.ipynb",
        ):
            nb = json.loads((ROOT / nb_name).read_text(encoding="utf-8"))
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]))

        for sub_nb_name in (
            "notebooks/boosting/23_submission_thermal_boosting_v4.ipynb",
            "notebooks/boosting/25_submission_thermal_boosting_v5.ipynb",
        ):
            sub_nb = json.loads((ROOT / sub_nb_name).read_text(encoding="utf-8"))
            imported: set[str] = set()
            for cell in sub_nb["cells"]:
                if cell["cell_type"] == "code":
                    for node in ast.walk(ast.parse("".join(cell["source"]))):
                        if isinstance(node, ast.Import):
                            imported.update(a.name.split(".")[0] for a in node.names)
                        elif isinstance(node, ast.ImportFrom) and node.module:
                            imported.add(node.module.split(".")[0])
            for forbidden in ("sklearn", "lightgbm", "torch", "scipy", "xgboost"):
                self.assertNotIn(forbidden, imported)

    def test_v5_neutral_parity_water_pump_invariance_and_occupancy_idle(self) -> None:
        meta = _make_fake_metadata()
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "hgb.npz"
            p2 = Path(tmp) / "lgbm.npz"
            _make_dummy_v4_forest(value=0.30, max_delta_k=0.75).save(p1)
            _make_dummy_v4_forest(value=0.60, max_delta_k=0.75).save(p2)

            # 1. Neutral V5 config matches V4 bit-for-bit
            neutral_v5 = ThermalBoostingV5Config(
                fine_setpoints=False,
                cooling_cop=3.0,
                comfort_margin_k=0.25,
                eco_margin_k=0.1,
                modulate_water_pressure=False,
                min_water_valve=1e-6,
                reward_aligned_cost=False,
                occupancy_aware=False,
            )
            cls_v4 = build_thermal_boosting_v4_policy_class(model_path=p1, residual_scale=1.0)
            cls_v5_neutral = build_thermal_boosting_v5_policy_class(
                model_path=p1, v5_config=neutral_v5, residual_scale=1.0
            )
            pol_v4 = cls_v4(meta, None)
            pol_v5n = cls_v5_neutral(meta, None)
            for t in range(18):
                obs = _make_obs(
                    meta,
                    zone_temps_k=(293.0 + 0.05 * t, 294.5, 297.0 - 0.04 * t),
                    oat_k=285.0,
                    occ_count=12.0,
                )
                a4 = pol_v4.get_action(obs)
                a5 = pol_v5n.get_action(obs)
                np.testing.assert_array_equal(a4["continuous_action"], a5["continuous_action"])
                np.testing.assert_array_equal(a4["discrete_action"], a5["discrete_action"])

            # 2. Water pump modulation preserves valve * sqrt(wp) duty invariance
            mod_v5 = ThermalBoostingV5Config(
                fine_setpoints=False,
                cooling_cop=3.0,
                comfort_margin_k=0.25,
                eco_margin_k=0.1,
                modulate_water_pressure=True,
                min_water_pressure_bar=0.5,
                min_water_valve=1e-6,
                reward_aligned_cost=False,
                occupancy_aware=False,
            )
            pol_base = cls_v5_neutral(meta, None)
            pol_mod = build_thermal_boosting_v5_policy_class(model_path=p1, v5_config=mod_v5)(meta, None)
            obs_mild_heat = _make_obs(
                meta, zone_temps_k=(294.1, 294.3, 294.2), oat_k=280.0, tw_k=320.0, occ_count=10.0
            )
            ab = pol_base.get_action(obs_mild_heat)
            am = pol_mod.get_action(obs_mild_heat)
            if ab["discrete_action"][-1] == 1:
                wp_b = 10.0 * (float(ab["continuous_action"][7]) + 1.0)
                wp_m = 10.0 * (float(am["continuous_action"][7]) + 1.0)
                self.assertLessEqual(wp_m, wp_b + 1e-6)
                for r_idx in (9, 11, 13):
                    vb = (float(ab["continuous_action"][r_idx]) + 1.0) / 2.0
                    vm = (float(am["continuous_action"][r_idx]) + 1.0) / 2.0
                    np.testing.assert_allclose(vm * np.sqrt(wp_m), vb * np.sqrt(wp_b), atol=1e-4)

            # 3. Occupancy-aware full idle turns AHU & boiler OFF when empty & not comfort/soon
            idle_v5 = ThermalBoostingV5Config(
                reward_aligned_cost=True,
                occupancy_aware=True,
                eco_cost_weight=0.0,
            )
            pol_idle = build_thermal_boosting_v5_policy_class(
                model_path=p1, secondary_model_path=p2, v5_config=idle_v5
            )(meta, None)
            # Test raw-count empty (num_occupants = 0.0) at night (comfort=0, soon=0, hour=00:00)
            obs_night_raw = _make_obs(
                meta, zone_temps_k=(285.0, 285.0, 285.0), oat_k=260.0, comfort_now=0.0, comfort_soon=0.0
            )
            idx = {n: i for i, n in enumerate(meta["observation_field_names"])}
            obs_night_raw[idx["hod_sin_000"]] = 0.0
            obs_night_raw[idx["hod_cos_000"]] = 1.0  # hour 0.0
            obs_night_raw[idx["num_occupants"]] = 0.0  # raw count = 0
            a_idle = pol_idle.get_action(obs_night_raw)
            self.assertEqual(int(a_idle["discrete_action"].sum()), 0)
            self.assertEqual(pol_idle.idle_steps, 1)

            # Test c=125 normalized empty (num_occupants = -125/126) also idles cleanly
            obs_night_norm = obs_night_raw.copy()
            obs_night_norm[idx["num_occupants"]] = -125.0 / 126.0
            a_idle2 = pol_idle.get_action(obs_night_norm)
            self.assertEqual(int(a_idle2["discrete_action"].sum()), 0)
            self.assertEqual(pol_idle.idle_steps, 2)

            # 4. OAT-gated ensemble switches between primary (cold) and secondary (warm)
            oat_v5 = ThermalBoostingV5Config(
                ensemble_mode="oat_gated", oat_gate_low_c=5.0, oat_gate_high_c=20.0
            )
            pol_oat = build_thermal_boosting_v5_policy_class(
                model_path=p1, secondary_model_path=p2, v5_config=oat_v5
            )(meta, None)
            for t in range(16):
                pol_oat.get_action(_make_obs(meta, zone_temps_k=(293.0, 293.0, 293.0), oat_k=270.0))
            diff_cold = float(np.mean(pol_oat.diagnostic["free_corrected"] - pol_oat.diagnostic["free"]))
            pol_oat.get_action(_make_obs(meta, zone_temps_k=(293.0, 293.0, 293.0), oat_k=305.0))
            diff_warm = float(np.mean(pol_oat.diagnostic["free_corrected"] - pol_oat.diagnostic["free"]))
            self.assertAlmostEqual(diff_cold, 0.30, places=4)
            self.assertAlmostEqual(diff_warm, 0.60, places=4)

    def test_v51_post_departure_adaptive_precond_boiler_boost_and_2d_pressure(self) -> None:
        meta = _make_fake_metadata()
        idx = {n: i for i, n in enumerate(meta["observation_field_names"])}
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "hgb.npz"
            _make_dummy_v4_forest(value=0.20, max_delta_k=0.75).save(p1)

            cfg_v51 = ThermalBoostingV5Config(
                reward_aligned_cost=True,
                occupancy_aware=True,
                eco_cost_weight=0.0,
                post_departure_idle=True,
                post_departure_min_hour=13.0,
                adaptive_precond=True,
                preheat_blend_override=1.0,
                max_cold_preheat_hours=3.0,
                max_warm_precool_hours=0.75,
                dynamic_water_temp=True,
                max_water_temp_boost_k=30.0,
                water_boost_shortfall_k=0.30,
                pressure_caps_pa=(250.0, 500.0, 950.0, 2000.0),
            )
            pol = build_thermal_boosting_v5_policy_class(model_path=p1, v5_config=cfg_v51)(meta, None)

            # Morning 10:00 occupied -> active
            obs_10 = _make_obs(meta, zone_temps_k=(298.5, 295.0, 295.0), oat_k=308.0, comfort_now=1.0, comfort_soon=1.0)
            angle_10 = 10.0 * 2.0 * np.pi / 24.0
            obs_10[idx["hod_sin_000"]] = np.sin(angle_10)
            obs_10[idx["hod_cos_000"]] = np.cos(angle_10)
            obs_10[idx["num_occupants"]] = 15.0  # raw occupied
            a10 = pol.get_action(obs_10)
            self.assertEqual(pol.diagnostic["comfort_weight"], 1.0)
            self.assertTrue(np.isfinite(a10["continuous_action"]).all())

            # Afternoon 16:00 empty AFTER occupants already visited today -> instant post-departure idle!
            obs_16 = obs_10.copy()
            angle_16 = 16.0 * 2.0 * np.pi / 24.0
            obs_16[idx["hod_sin_000"]] = np.sin(angle_16)
            obs_16[idx["hod_cos_000"]] = np.cos(angle_16)
            obs_16[idx["num_occupants"]] = 0.0  # empty
            a16 = pol.get_action(obs_16)
            self.assertEqual(pol.diagnostic["comfort_weight"], 0.0)
            self.assertEqual(int(a16["discrete_action"].sum()), 0)

            # Severe cold deficit while occupied -> dynamic boiler tw boost activates (> -1.0)
            obs_freeze = _make_obs(
                meta, zone_temps_k=(285.0, 285.0, 285.0), oat_k=245.0, tw_k=310.0, comfort_now=1.0, comfort_soon=1.0
            )
            obs_freeze[idx["hod_sin_000"]] = np.sin(angle_10)
            obs_freeze[idx["hod_cos_000"]] = np.cos(angle_10)
            obs_freeze[idx["num_occupants"]] = 20.0
            a_frz = pol.get_action(obs_freeze)
            self.assertEqual(int(a_frz["discrete_action"][-1]), 1)
            self.assertGreater(float(a_frz["continuous_action"][6]), -1.0)


if __name__ == "__main__":
    unittest.main()
