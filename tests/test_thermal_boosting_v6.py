"""Unit tests for Thermal Boosting V6 (Gen-3.5 on VacancyAwareThermalPolicy)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from smart_buildings.learning.thermal_boosting_v4 import CompiledResidualForestV4
from smart_buildings.learning.thermal_boosting_v6 import (
    FEATURE_NAMES_V6_VACANCY,
    FEATURE_VERSION_V6,
    InstrumentedVacancyTeacherV6,
    ThermalBoostingV6Config,
    ThermalZoneFeatureEncoderV6,
    build_thermal_boosting_v6_policy_class,
    collect_v6_vacancy_rollouts,
    resolve_economic_options,
    resolve_vacancy_config,
)
from smart_buildings.learning.vacancy_teacher import VacancyAwareThermalPolicy


def _make_synthetic_metadata(occ_mean: float = 0.0, occ_std: float = 1.0) -> dict:
    zones = ["VAV_2", "VAV_1"]  # intentionally unsorted to test zone alignment
    fields: list[str] = []
    for z in zones:
        fields.extend([
            f"{z}_zone_air_temperature_sensor",
            f"{z}_zone_air_heating_temperature_setpoint_sensor",
            f"{z}_zone_air_cooling_temperature_setpoint_sensor",
            f"{z}_supply_air_damper_percentage_command",
            f"{z}_reheat_valve_percentage_command",
            f"{z}_supply_air_flowrate_setpoint",
        ])
    fields.extend([
        "ahs_AHU_1_outside_air_temperature_sensor",
        "ahs_AHU_1_supply_air_temperature_sensor",
        "ahs_AHU_1_supervisor_run_command",
        "hws_supply_water_temperature_sensor",
        "comfort_mode_now",
        "comfort_mode_soon",
        "num_occupants",
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
    ])
    return {
        "comfort_temp_window": [294.15, 297.15],
        "eco_temp_window": [288.15, 303.15],
        "morning_start_hour": 7.0,
        "evening_start_hour": 19.0,
        "n_discrete_action": 2,
        "n_continuous_action": 9,
        "temp_indices": [0],
        "pressure_indices": [1],
        "recirculation_indices": [2],
        "water_indices": [7, 8],
        "zone_action_indices": {
            "VAV_2": {
                "supply_air_damper_percentage_command": 3,
                "reheat_valve_percentage_command": 4,
            },
            "VAV_1": {
                "supply_air_damper_percentage_command": 5,
                "reheat_valve_percentage_command": 6,
            },
        },
        "ahu_zone_assignments": {"AHU_1": ["room_2", "room_1"]},
        "observation_field_names": fields,
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "zone_air_heating_temperature_setpoint_sensor": {"sample_mean": 294.15, "sample_std": 2.0},
            "zone_air_cooling_temperature_setpoint_sensor": {"sample_mean": 297.15, "sample_std": 2.0},
            "outside_air_temperature_sensor": {"sample_mean": 285.0, "sample_std": 10.0},
            "supply_air_temperature_sensor": {"sample_mean": 290.0, "sample_std": 5.0},
            "hws_supply_water_temperature_sensor": {"sample_mean": 330.0, "sample_std": 20.0},
            "num_occupants": {"sample_mean": occ_mean, "sample_std": occ_std},
        },
    }


def _make_obs_sequence(
    meta: dict,
    steps: int = 32,
    occ_mean: float = 0.0,
    occ_std: float = 1.0,
) -> np.ndarray:
    rng = np.random.default_rng(7)
    n_obs = len(meta["observation_field_names"])
    lookup = {name: i for i, name in enumerate(meta["observation_field_names"])}
    obs = np.zeros((steps, n_obs), dtype=np.float64)
    for t in range(steps):
        hour = (7.0 + t / 12.0) % 24.0
        angle = 2.0 * np.pi * hour / 24.0
        obs[t, lookup["hod_sin_000"]] = np.sin(angle)
        obs[t, lookup["hod_cos_000"]] = np.cos(angle)
        obs[t, lookup["dow_sin_000"]] = np.sin(2.0 * np.pi * 1.0 / 7.0)
        obs[t, lookup["dow_cos_000"]] = np.cos(2.0 * np.pi * 1.0 / 7.0)
        obs[t, lookup["comfort_mode_now"]] = 1.0
        obs[t, lookup["comfort_mode_soon"]] = 1.0
        occ_count = 0.0 if t >= 15 else 25.0
        obs[t, lookup["num_occupants"]] = (occ_count - occ_mean) / occ_std
        obs[t, lookup["ahs_AHU_1_outside_air_temperature_sensor"]] = 278.0 + 0.1 * t
        obs[t, lookup["ahs_AHU_1_supply_air_temperature_sensor"]] = 291.0
        obs[t, lookup["ahs_AHU_1_supervisor_run_command"]] = 1.0
        obs[t, lookup["hws_supply_water_temperature_sensor"]] = 350.0 if t < 16 else 310.0
        for z_idx, z in enumerate(["VAV_2", "VAV_1"]):
            temp_k = 292.0 + 0.12 * t + 0.4 * z_idx + float(rng.normal(0.0, 0.05))
            obs[t, lookup[f"{z}_zone_air_temperature_sensor"]] = (temp_k - 295.0) / 5.0
            obs[t, lookup[f"{z}_zone_air_heating_temperature_setpoint_sensor"]] = 294.15
            obs[t, lookup[f"{z}_zone_air_cooling_temperature_setpoint_sensor"]] = 297.15
            obs[t, lookup[f"{z}_supply_air_damper_percentage_command"]] = 0.2
            obs[t, lookup[f"{z}_reheat_valve_percentage_command"]] = 0.1
            obs[t, lookup[f"{z}_supply_air_flowrate_setpoint"]] = 0.3
    return obs


def _make_dummy_v6_forest(val: float = 0.25) -> CompiledResidualForestV4:
    forest = {
        "base_score": float(val),
        "max_depth": 1,
        "roots": np.array([0], dtype=np.int32),
        "feature_idx": np.array([0, 0, 0], dtype=np.int32),
        "threshold": np.array([20.0, 0.0, 0.0], dtype=np.float64),
        "left": np.array([1, 1, 2], dtype=np.int32),
        "right": np.array([2, 1, 2], dtype=np.int32),
        "value": np.array([0.0, 0.10, -0.05], dtype=np.float64),
    }
    return CompiledResidualForestV4(
        feature_version=FEATURE_VERSION_V6,
        forest=forest,
        backend="hist_gbm",
        objective="squared_error",
        max_delta_k=0.75,
        min_model_updates=2,
    )


class ThermalBoostingV6Tests(unittest.TestCase):
    def test_v6_encoder_episode_vs_step_parity_and_occ_decoding(self) -> None:
        for occ_mean, occ_std in ((0.0, 1.0), (125.0, 126.0)):
            meta = _make_synthetic_metadata(occ_mean=occ_mean, occ_std=occ_std)
            obs = _make_obs_sequence(meta, steps=24, occ_mean=occ_mean, occ_std=occ_std)
            enc = ThermalZoneFeatureEncoderV6(meta)
            ep_feats = enc.transform_episode(obs)
            self.assertEqual(ep_feats.shape, (24, 2, len(FEATURE_NAMES_V6_VACANCY)))
            self.assertEqual(ep_feats.shape[-1], 33)

            enc.reset()
            step_feats = np.stack([enc.transform_step(obs[t]) for t in range(len(obs))], axis=0)
            np.testing.assert_allclose(ep_feats, step_feats, atol=1e-12, rtol=1e-12)

            # Verify boiler_water_temp_c (idx 30) and is_empty_building (idx 31)
            self.assertAlmostEqual(ep_feats[0, 0, 30], 350.0 - 273.15, places=6)
            self.assertAlmostEqual(ep_feats[20, 0, 30], 310.0 - 273.15, places=6)
            self.assertAlmostEqual(ep_feats[0, 0, 31], 0.0, places=6)
            self.assertAlmostEqual(ep_feats[20, 0, 31], 1.0, places=6)
            # est_occupants_norm (idx 27) should be 25/20 = 1.25 when occupied and 0 when empty
            self.assertAlmostEqual(ep_feats[0, 0, 27], 1.25, places=6)
            self.assertAlmostEqual(ep_feats[20, 0, 27], 0.0, places=6)

    def test_bit_for_bit_parity_with_vacancy_teacher(self) -> None:
        meta = _make_synthetic_metadata(occ_mean=125.0, occ_std=126.0)
        obs = _make_obs_sequence(meta, steps=30, occ_mean=125.0, occ_std=126.0)
        cfg = resolve_vacancy_config()
        opts = resolve_economic_options()
        ref = VacancyAwareThermalPolicy(dict(meta), None, config=cfg, **opts)
        inst = InstrumentedVacancyTeacherV6(meta, None)

        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / "v6_model.npz"
            _make_dummy_v6_forest().save(m_path)
            zero_cls = build_thermal_boosting_v6_policy_class(
                model_path=m_path,
                v6_config=ThermalBoostingV6Config(
                    residual_scale=0.0,
                    vacancy_grace_steps=12,
                    comfort_margin=0.10,
                    use_upgraded_allocator=False,
                ),
            )
            zero_pol = zero_cls(meta, None)

            for t in range(len(obs)):
                a_ref = ref.get_action(obs[t])
                a_inst = inst.get_action(obs[t])
                a_zero = zero_pol.get_action(obs[t])
                np.testing.assert_array_equal(a_ref["continuous_action"], a_inst["continuous_action"])
                np.testing.assert_array_equal(a_ref["discrete_action"], a_inst["discrete_action"])
                np.testing.assert_array_equal(a_ref["continuous_action"], a_zero["continuous_action"])
                np.testing.assert_array_equal(a_ref["discrete_action"], a_zero["discrete_action"])

            trace = inst.build_residual_trace(min_model_updates=2)
            self.assertEqual(tuple(trace["zone_ids"].tolist()), ("VAV_1", "VAV_2"))
            self.assertEqual(trace["r_free_target"].shape, (30, 2))
            self.assertTrue(np.any(trace["valid_mask"]))
            self.assertEqual(zero_pol.fallback_steps, 0)
            self.assertEqual(zero_pol.tree_active_steps, 0)

    def test_ensemble_and_upgraded_2d_allocator(self) -> None:
        meta = _make_synthetic_metadata()
        obs = _make_obs_sequence(meta, steps=25)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "hgb.npz"
            p2 = Path(tmp) / "lgbm.npz"
            _make_dummy_v6_forest(0.20).save(p1)
            _make_dummy_v6_forest(-0.10).save(p2)

            reloaded = CompiledResidualForestV4.load(p1)
            self.assertEqual(reloaded.feature_version, FEATURE_VERSION_V6)
            self.assertEqual(len(reloaded.feature_names), 33)

            cls = build_thermal_boosting_v6_policy_class(
                model_path=p1,
                secondary_model_path=p2,
                v6_config=ThermalBoostingV6Config(
                    residual_scale=1.0,
                    max_delta_k=0.75,
                    min_model_updates=2,
                    secondary_weight=0.5,
                    vacancy_grace_steps=6,
                    comfort_margin=0.05,
                    use_upgraded_allocator=True,
                    fine_setpoints=True,
                    cooling_cop=3.5,
                    pressure_caps_pa=(250.0, 500.0, 950.0, 2000.0),
                ),
            )
            pol = cls(meta, None)
            for t in range(len(obs)):
                act = pol.get_action(obs[t])
                self.assertTrue(np.isfinite(act["continuous_action"]).all())
                self.assertTrue(np.all(act["continuous_action"] >= -1.0))
                self.assertTrue(np.all(act["continuous_action"] <= 1.0))
            self.assertGreater(pol.tree_active_steps, 15)
            self.assertEqual(pol.fallback_steps, 0)

    def test_holdout_leakage_guard_and_rollout_dataset_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                collect_v6_vacancy_rollouts(
                    tmp,
                    tmp,
                    scenarios=[("building_train_7", "atlanta_8")],
                )

            comp_dir = Path(tmp) / "comp"
            sc_dir = comp_dir / "smart_buildings/training_scenarios/building_train_1/atlanta_2"
            sc_dir.mkdir(parents=True)
            (sc_dir / "config.gin").write_text("# dummy\n", encoding="utf-8")
            out_dir = Path(tmp) / "out"

            meta = _make_synthetic_metadata()
            obs = _make_obs_sequence(meta, steps=40).astype(np.float32)

            def _fake_runner(_sc_dir: Path, steps: int, _seed: int):
                inst = InstrumentedVacancyTeacherV6(meta, None)
                for t in range(steps):
                    inst.get_action(obs[t])
                trace = inst.build_residual_trace(min_model_updates=2)
                rewards = np.full(steps, -0.01, dtype=np.float32)
                metrics = {
                    "total_reward": float(rewards.sum()),
                    "mean_reward": -0.01,
                    "score": 0.01,
                    "comfort_regret": 0.001,
                    "energy_cost": 0.02,
                    "carbon_emission": 0.02,
                }
                return meta, obs, rewards, trace, metrics

            rep = collect_v6_vacancy_rollouts(
                comp_dir,
                out_dir,
                scenarios=[("building_train_1", "atlanta_2")],
                steps=40,
                max_workers=1,
                episode_runner=_fake_runner,
            )
            self.assertEqual(rep["scenario_count"], 1)

            from smart_buildings.learning.thermal_boosting_v6 import (
                build_v6_residual_dataset_from_rollouts,
            )

            xf, yf, xv, yv, ep_logs = build_v6_residual_dataset_from_rollouts(
                out_dir,
                expected_steps=40,
                require_all_20=False,
                train_fraction=0.6,
                purge_steps=2,
                stride=1,
            )
            self.assertEqual(len(ep_logs), 1)
            self.assertEqual(xf.shape[1], 33)
            self.assertEqual(xv.shape[1], 33)
            self.assertGreater(len(yf), 0)
            self.assertGreater(len(yv), 0)

    def test_v6_notebooks_syntax_and_nb30_zero_ml_imports(self) -> None:
        import ast
        import base64
        import json

        root = Path(__file__).resolve().parents[1]
        nb_paths = [
            root / "notebooks/boosting/27_collect_thermal_vacancy_rollouts.ipynb",
            root / "notebooks/boosting/28_train_thermal_boosting_v6.ipynb",
            root / "notebooks/boosting/29_validate_thermal_boosting_v6.ipynb",
            root / "notebooks/boosting/30_submission_thermal_boosting_v6.ipynb",
        ]
        for path in nb_paths:
            self.assertTrue(path.is_file(), f"Missing generated notebook {path}")
            nb = json.loads(path.read_text(encoding="utf-8"))
            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    ast.parse(src, filename=f"{path.name}#cell{idx}")

        nb30 = json.loads(nb_paths[-1].read_text(encoding="utf-8"))
        forbidden = {"sklearn", "lightgbm", "torch", "scipy"}
        for cell in nb30["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden)

        # Verify NB 30 embedded base64 modules decode cleanly and contain zero ML imports
        boot_src = "".join(nb30["cells"][1]["source"])
        ns: dict = {}
        # Extract only the _EMBEDDED_MODULES_B64 dict via AST literal_eval
        for node in ast.walk(ast.parse(boot_src)):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "_EMBEDDED_MODULES_B64":
                        ns["mods"] = ast.literal_eval(node.value)
        self.assertEqual(
            sorted(ns["mods"].keys()),
            ["thermal_boosting_v4.py", "thermal_boosting_v6.py", "vacancy_teacher.py"],
        )
        for fname, b64 in ns["mods"].items():
            text = base64.b64decode(b64).decode("utf-8")
            tree = ast.parse(text, filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden)


if __name__ == "__main__":
    unittest.main()
