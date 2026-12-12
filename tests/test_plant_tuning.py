"""Unit tests for configurable plant policies, anti-leakage tuning, and submission."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import build_plant_tuning_notebook, build_submission_policy
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.learning.plant_tuning import (
    ConfigurablePlantPolicy,
    DEFAULT_EVAL_SCENARIOS,
    HybridZonePlantPolicy,
    PLANT_PRESETS,
    PlantConfig,
    run_coordinate_search,
    run_policy_evaluation,
)
from smart_buildings.learning.zone_baseline import (
    FEATURE_NAMES,
    LearnedZonePolicy,
    RidgeModel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_synthetic_building_fixture() -> tuple[dict, dict, dict[str, int]]:
    """Create a realistic 2-AHU, 3-zone building metadata + action_spec fixture."""
    zones = ("VAV_1", "VAV_2", "VAV_3")
    ahu_zone_assignments = {
        "ahu_1": ["room_1", "room_2"],
        "ahu_2": ["room_3"],
    }

    field_names: list[str] = []
    for z in zones:
        field_names.extend([
            f"{z}_zone_air_temperature_sensor",
            f"{z}_zone_air_heating_temperature_setpoint_sensor",
            f"{z}_zone_air_cooling_temperature_setpoint_sensor",
            f"{z}_supply_air_damper_percentage_command",
            f"{z}_reheat_valve_percentage_command",
            f"{z}_supply_air_flowrate_setpoint",
        ])
    for ahu in ("ahu_1", "ahu_2"):
        field_names.extend([
            f"ahs_{ahu}_outside_air_temperature_sensor",
            f"ahs_{ahu}_supply_air_temperature_sensor",
            f"ahs_{ahu}_supervisor_run_command",
        ])
    field_names.extend([
        "comfort_mode_now",
        "comfort_mode_soon",
        "num_occupants",
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
    ])
    lookup = {name: i for i, name in enumerate(field_names)}

    # Continuous actions:
    # 0,1: AHU supply air temp; 2,3: AHU static pressure; 4,5: AHU recirculation;
    # 6: water temp; 7: water diff pressure; 8..13: 3 zones x (damper, reheat)
    zone_action_indices = {
        "VAV_1": {
            "supply_air_damper_percentage_command": 8,
            "reheat_valve_percentage_command": 9,
        },
        "VAV_2": {
            "supply_air_damper_percentage_command": 10,
            "reheat_valve_percentage_command": 11,
        },
        "VAV_3": {
            "supply_air_damper_percentage_command": 12,
            "reheat_valve_percentage_command": 13,
        },
    }
    n_continuous = 14
    n_discrete = 3  # 0: ahu_1 run, 1: ahu_2 run, 2: water pump run

    metadata = {
        "n_discrete_action": n_discrete,
        "n_continuous_action": n_continuous,
        "temp_indices": [0, 1],
        "pressure_indices": [2, 3, 7],
        "recirculation_indices": [4, 5],
        "water_indices": [6],
        "zone_action_indices": zone_action_indices,
        "zone_temp_indices": [lookup[f"{z}_zone_air_temperature_sensor"] for z in zones],
        "observation_field_names": field_names,
        "ahu_zone_assignments": ahu_zone_assignments,
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (290.0, 301.0),
        "morning_start_hour": 8,
        "evening_start_hour": 18,
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "outside_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 10.0},
            "supply_air_temperature_sensor": {"sample_mean": 290.0, "sample_std": 5.0},
        },
    }
    action_spec = {
        "continuous_action": SimpleNamespace(
            shape=(n_continuous,),
            low=np.full(n_continuous, -1.0, dtype=np.float32),
            high=np.full(n_continuous, 1.0, dtype=np.float32),
        ),
        "discrete_action": SimpleNamespace(
            shape=(n_discrete,),
            low=np.zeros(n_discrete, dtype=np.int32),
            high=np.ones(n_discrete, dtype=np.int32),
        ),
    }
    return metadata, action_spec, lookup


def make_observation_sequence(
    lookup: dict[str, int],
    steps: int = 60,
    *,
    shifted_occupancy: bool = False,
) -> np.ndarray:
    """Generate varied observations covering heating, cooling, deadband, and holidays."""
    rng = np.random.default_rng(12345)
    width = len(lookup)
    obs = np.zeros((steps, width), dtype=np.float32)

    for t in range(steps):
        hour = (t * 2) % 24
        day = (t // 12) % 7
        hod_angle = 2.0 * np.pi * (hour + 0.25) / 24.0
        dow_angle = 2.0 * np.pi * (day + 0.1) / 7.0
        obs[t, lookup["hod_sin_000"]] = np.sin(hod_angle)
        obs[t, lookup["hod_cos_000"]] = np.cos(hod_angle)
        obs[t, lookup["dow_sin_000"]] = np.sin(dow_angle)
        obs[t, lookup["dow_cos_000"]] = np.cos(dow_angle)

        # Simulate a holiday on day == 2 where clock looks like weekday work hour
        # but sensor band stays at eco (290..301 K).
        is_holiday = day == 2
        is_work = (day < 5) and (8 <= hour < 18) and not is_holiday
        comfort_soon = (day < 5) and (hour == 7) and not is_holiday
        lo, hi = (294.0, 297.0) if is_work else (290.0, 301.0)

        obs[t, lookup["comfort_mode_now"]] = 1.0 if is_work else 0.0
        obs[t, lookup["comfort_mode_soon"]] = 1.0 if comfort_soon else 0.0
        raw_occ = float(15 * ((t % 5) + 1)) if is_work else 0.0
        obs[t, lookup["num_occupants"]] = (
            (raw_occ - 125.0) / 126.0 if shifted_occupancy else raw_occ
        )

        # Vary temperatures across cold (288K), comfortable (295.5K), and hot (303K)
        base_temps_k = [
            288.0 + 15.0 * (0.5 + 0.5 * np.sin(0.3 * t)),
            295.5 + 4.0 * np.cos(0.25 * t),
            291.0 + 12.0 * (0.5 + 0.5 * np.cos(0.4 * t)),
        ]
        for idx, z in enumerate(("VAV_1", "VAV_2", "VAV_3")):
            obs[t, lookup[f"{z}_zone_air_temperature_sensor"]] = (base_temps_k[idx] - 295.0) / 5.0
            obs[t, lookup[f"{z}_zone_air_heating_temperature_setpoint_sensor"]] = lo
            obs[t, lookup[f"{z}_zone_air_cooling_temperature_setpoint_sensor"]] = hi
            obs[t, lookup[f"{z}_supply_air_damper_percentage_command"]] = rng.uniform(-1.0, 1.0)
            obs[t, lookup[f"{z}_reheat_valve_percentage_command"]] = rng.uniform(-1.0, 1.0)
            obs[t, lookup[f"{z}_supply_air_flowrate_setpoint"]] = rng.uniform(0.1, 1.0)

        for ahu in ("ahu_1", "ahu_2"):
            oat_k = 282.0 + 20.0 * (0.5 + 0.5 * np.sin(0.2 * t))
            obs[t, lookup[f"ahs_{ahu}_outside_air_temperature_sensor"]] = oat_k
            obs[t, lookup[f"ahs_{ahu}_supply_air_temperature_sensor"]] = 0.0
            obs[t, lookup[f"ahs_{ahu}_supervisor_run_command"]] = 1.0 if is_work else -1.0

    return obs


def make_dummy_ridge_model(path: Path) -> RidgeModel:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, len(FEATURE_NAMES)))
    y = np.clip(rng.uniform(-0.8, 0.8, size=(200, 2)), -1.0, 1.0)
    model = RidgeModel.fit(x, y, alpha=1.0)
    model.save(path)
    return model


class PlantTuningUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.metadata, self.action_spec, self.lookup = make_synthetic_building_fixture()
        self.observations = make_observation_sequence(self.lookup, steps=60)

    def test_baseline_preset_matches_pid_water_bit_for_bit(self) -> None:
        ref = PIDWaterResetPolicy(self.metadata, self.action_spec)
        cand = ConfigurablePlantPolicy(
            self.metadata, self.action_spec, plant_config="baseline"
        )
        for step_obs in self.observations:
            a_ref = ref.get_action(step_obs)
            a_cand = cand.get_action(step_obs)
            np.testing.assert_array_equal(a_cand["continuous_action"], a_ref["continuous_action"])
            np.testing.assert_array_equal(a_cand["discrete_action"], a_ref["discrete_action"])

    def test_hybrid_baseline_matches_learned_zone_policy_and_handles_fallback(self) -> None:
        with TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "zone_ridge.npz"
            make_dummy_ridge_model(model_path)

            ref = LearnedZonePolicy(self.metadata, self.action_spec, model_path=model_path)
            cand = HybridZonePlantPolicy(
                self.metadata,
                self.action_spec,
                model_path=model_path,
                plant_config="baseline",
            )
            for step_obs in self.observations[:30]:
                a_ref = ref.get_action(step_obs)
                a_cand = cand.get_action(step_obs)
                np.testing.assert_array_equal(
                    a_cand["continuous_action"], a_ref["continuous_action"]
                )
                np.testing.assert_array_equal(
                    a_cand["discrete_action"], a_ref["discrete_action"]
                )
            self.assertEqual(cand.prediction_steps, 30)
            self.assertEqual(cand.fallback_steps, 0)

            bad_obs = self.observations[0].copy()
            bad_obs[self.lookup["VAV_1_zone_air_temperature_sensor"]] = np.nan
            fallback_action = cand.get_action(bad_obs)
            self.assertEqual(cand.fallback_steps, 1)
            self.assertTrue(np.isfinite(fallback_action["continuous_action"]).all())

    def test_all_presets_and_controls_stay_in_bounds_and_behave_as_expected(self) -> None:
        for preset_name in PLANT_PRESETS:
            with self.subTest(preset=preset_name):
                policy = ConfigurablePlantPolicy(
                    self.metadata, self.action_spec, plant_config=preset_name
                )
                for step_obs in self.observations:
                    act = policy.get_action(step_obs)
                    cont, disc = act["continuous_action"], act["discrete_action"]
                    self.assertTrue(np.isfinite(cont).all())
                    self.assertTrue(((cont >= -1.0) & (cont <= 1.0)).all())
                    self.assertTrue(np.isin(disc, [0, 1]).all())

        # Verify soft fan exponent lowers fan pressure at intermediate |u|
        base_p = ConfigurablePlantPolicy(self.metadata, self.action_spec, plant_config="baseline")
        soft_p = ConfigurablePlantPolicy(
            self.metadata, self.action_spec, plant_config="soft_fan_econ"
        )
        self.assertLess(soft_p._commanded_pressure(0.5), base_p._commanded_pressure(0.5))
        self.assertAlmostEqual(soft_p._commanded_pressure(1.0), 1.0)
        self.assertAlmostEqual(soft_p._commanded_pressure(0.0), -1.0)

        # Verify heating_only_pump turns pump off when cooling only
        cooling_obs = self.observations[0].copy()
        for z in ("VAV_1", "VAV_2", "VAV_3"):
            cooling_obs[self.lookup[f"{z}_zone_air_temperature_sensor"]] = (305.0 - 295.0) / 5.0
            cooling_obs[self.lookup[f"{z}_zone_air_heating_temperature_setpoint_sensor"]] = 294.0
            cooling_obs[self.lookup[f"{z}_zone_air_cooling_temperature_setpoint_sensor"]] = 297.0

        pump_default = ConfigurablePlantPolicy(
            self.metadata,
            self.action_spec,
            plant_config=PlantConfig(use_sensor_band=True, heating_only_pump=False),
        ).get_action(cooling_obs)
        pump_heating_only = ConfigurablePlantPolicy(
            self.metadata,
            self.action_spec,
            plant_config=PlantConfig(use_sensor_band=True, heating_only_pump=True),
        ).get_action(cooling_obs)
        self.assertEqual(pump_default["discrete_action"][2], 1)
        self.assertEqual(pump_heating_only["discrete_action"][2], 0)
        self.assertEqual(pump_heating_only["continuous_action"][7], -1.0)

    def test_occupancy_detection_handles_both_raw_and_shifted_signals(self) -> None:
        shifted_obs = make_observation_sequence(self.lookup, steps=24, shifted_occupancy=True)
        policy = ConfigurablePlantPolicy(
            self.metadata, self.action_spec, plant_config="occupancy_aware"
        )
        # Step with 0 occupants -> (-125 / 126) -> unoccupied
        zero_occ_obs = shifted_obs[0].copy()
        zero_occ_obs[self.lookup["num_occupants"]] = -125.0 / 126.0
        zero_occ_obs[self.lookup["comfort_mode_soon"]] = 0.0
        self.assertTrue(policy._is_unoccupied(zero_occ_obs))

        # Step with 20 occupants -> (-105 / 126 < 0, but > -124.5/126) -> occupied!
        twenty_occ_obs = shifted_obs[0].copy()
        twenty_occ_obs[self.lookup["num_occupants"]] = -105.0 / 126.0
        self.assertFalse(policy._is_unoccupied(twenty_occ_obs))

        # Step with 130 occupants -> (+5 / 126 > 0 after _occ_shifted=True) -> occupied!
        high_occ_obs = shifted_obs[0].copy()
        high_occ_obs[self.lookup["num_occupants"]] = 5.0 / 126.0
        self.assertFalse(policy._is_unoccupied(high_occ_obs))

    def test_plant_config_validation_and_persistence(self) -> None:
        with self.assertRaises(ValueError):
            PlantConfig(fan_pressure_exponent=0.0)
        with self.assertRaises(ValueError):
            PlantConfig(kp=-0.1)
        with self.assertRaises(ValueError):
            PlantConfig(occupancy_mode="invalid")
        with self.assertRaises(ValueError):
            PlantConfig.from_mapping({"unknown_flag": True})

        with TemporaryDirectory() as tmp:
            cfg = PLANT_PRESETS["soft_fan_econ"]
            cfg_path = Path(tmp) / "plant_config.json"
            cfg.save(cfg_path, metadata={"note": "unit-test"})
            loaded = PlantConfig.load(cfg_path)
            self.assertEqual(loaded, cfg)
            self.assertEqual(loaded.config_hash(), cfg.config_hash())

    def test_coordinate_search_blocks_holdout_leakage_and_resumes_receipts(self) -> None:
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tune_out"
            model_path = Path(tmp) / "zone_ridge.npz"
            make_dummy_ridge_model(model_path)

            # Holdout building 7 or 8 must fail immediately before running any simulator.
            with self.assertRaises(ValueError):
                run_coordinate_search(
                    source_root=REPO_ROOT,
                    output_dir=out_dir,
                    model_path=model_path,
                    scenarios=[("building_train_1", "fairbanks_1"), ("building_train_7", "fairbanks_7")],
                    steps=288,
                )

            sim_calls = {"count": 0}

            def fake_simulator(
                work_dir, building, weather, label, cfg: PlantConfig, m_path, steps, seed
            ):
                sim_calls["count"] += 1
                # Synthetic convex objective minimized at fan_pressure_exponent=1.25, heating_only_pump=True
                base = 0.060 if building == "building_train_1" else 0.050
                penalty = 0.004 * abs(cfg.fan_pressure_exponent - 1.25) + (
                    0.0 if cfg.heating_only_pump else 0.003
                )
                score = base + penalty
                return {
                    "total_reward": -score * steps,
                    "mean_reward": -score,
                    "score": score,
                    "comfort_regret": score * 0.5,
                    "energy_cost": score * 1.2,
                    "carbon_emission": score * 1.3,
                    "weighted_comfort_penalty": 0.6 * score * 0.5,
                    "weighted_energy_penalty": 0.2 * score * 1.2,
                    "weighted_carbon_penalty": 0.2 * score * 1.3,
                    "prediction_steps": steps,
                    "fallback_steps": 0,
                }

            scenarios = [("building_train_1", "fairbanks_1"), ("building_train_2", "phoenix_6")]
            search_space = {
                "fan_pressure_exponent": [1.0, 1.25, 1.5],
                "heating_only_pump": [False, True],
            }
            report = run_coordinate_search(
                source_root=REPO_ROOT,
                output_dir=out_dir,
                model_path=model_path,
                scenarios=scenarios,
                search_space=search_space,
                steps=288,
                resume=True,
                simulator_fn=fake_simulator,
            )
            self.assertEqual(report["best_config"]["fan_pressure_exponent"], 1.25)
            self.assertTrue(report["best_config"]["heating_only_pump"])
            self.assertTrue((out_dir / "plant_config.json").is_file())
            self.assertTrue((out_dir / "tuning_results.csv").is_file())
            self.assertTrue((out_dir / "tuning_summary.csv").is_file())

            calls_first_run = sim_calls["count"]
            self.assertEqual(calls_first_run, 4 * 2)  # 4 unique configs x 2 scenarios

            # Second run with resume=True must load 100% from receipts (0 new sim calls)
            report_resumed = run_coordinate_search(
                source_root=REPO_ROOT,
                output_dir=out_dir,
                model_path=model_path,
                scenarios=scenarios,
                search_space=search_space,
                steps=288,
                resume=True,
                simulator_fn=fake_simulator,
            )
            self.assertEqual(sim_calls["count"], calls_first_run)
            self.assertEqual(report_resumed["best_config"], report["best_config"])

    def test_policy_evaluation_enforces_holdout_and_writes_4_metric_reports(self) -> None:
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "eval_out"
            model_path = Path(tmp) / "zone_ridge.npz"
            make_dummy_ridge_model(model_path)

            with self.assertRaises(ValueError):
                run_policy_evaluation(
                    source_root=REPO_ROOT,
                    output_dir=out_dir,
                    candidates=["baseline"],
                    model_path=model_path,
                    scenarios=[("building_train_1", "fairbanks_1")],
                    steps=288,
                )

            def fake_eval_sim(work_dir, building, weather, label, cfg: PlantConfig, m_path, steps, seed):
                if m_path is None:
                    score = 0.060
                elif cfg.use_sensor_band and cfg.use_worst_zone:
                    score = 0.044
                else:
                    score = 0.048
                return {
                    "total_reward": -score * steps,
                    "mean_reward": -score,
                    "score": score,
                    "comfort_regret": 0.02,
                    "energy_cost": 0.08,
                    "carbon_emission": 0.10,
                    "weighted_comfort_penalty": 0.012,
                    "weighted_energy_penalty": 0.016,
                    "weighted_carbon_penalty": 0.020,
                    "prediction_steps": steps if m_path else 0,
                    "fallback_steps": 0,
                }

            report = run_policy_evaluation(
                source_root=REPO_ROOT,
                output_dir=out_dir,
                candidates=["baseline", "sensor_band_worst_zone"],
                model_path=model_path,
                include_pure_baseline=True,
                scenarios=DEFAULT_EVAL_SCENARIOS,
                steps=8640,
                simulator_fn=fake_eval_sim,
            )
            self.assertEqual(report["status"], "complete_holdout_evaluation")
            self.assertEqual(report["best_policy"], "sensor_band_worst_zone")
            self.assertIn("pid_water", report["scores"])
            self.assertTrue((out_dir / "evaluation_results.csv").is_file())
            self.assertTrue((out_dir / "evaluation_summary.csv").is_file())
            self.assertTrue((out_dir / "evaluation_report.json").is_file())

    def test_submission_builder_executes_pure_numpy_without_smart_buildings_package(self) -> None:
        with TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "zone_ridge.npz"
            make_dummy_ridge_model(model_path)
            model_sha = build_submission_policy. _resolve_expected_sha(None, has_plant=False)
            self.assertIsNotNone(model_sha)

            for plant_cfg in (None, PLANT_PRESETS["sensor_band_worst_zone"], PLANT_PRESETS["soft_fan_econ"]):
                with self.subTest(plant_cfg=plant_cfg):
                    source = build_submission_policy.build_submission_policy_source(
                        plant_config=plant_cfg,
                        expected_model_sha256=None,
                    )
                    # Block `import smart_buildings` to prove standalone Internet-Off compatibility
                    real_import = builtins.__import__

                    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
                        if name == "smart_buildings" or name.startswith("smart_buildings."):
                            raise ImportError(f"Blocked package import in standalone mode: {name}")
                        return real_import(name, globals, locals, fromlist, level)

                    ns: dict = {"__name__": "standalone_submission_test"}
                    builtins.__import__ = guarded_import
                    try:
                        exec(compile(source, "04_submission_policy.py", "exec"), ns)
                        standalone = ns["StandaloneRidgePolicy"](
                            self.metadata,
                            self.action_spec,
                            model_path=model_path,
                            expected_sha256=None,
                        )
                    finally:
                        builtins.__import__ = real_import

                    ref_policy = HybridZonePlantPolicy(
                        self.metadata,
                        self.action_spec,
                        model_path=model_path,
                        plant_config=plant_cfg or "baseline",
                    )
                    for step_obs in self.observations[:20]:
                        a_sub = standalone.get_action(step_obs)
                        a_ref = ref_policy.get_action(step_obs)
                        np.testing.assert_array_equal(
                            a_sub["continuous_action"], a_ref["continuous_action"]
                        )
                        np.testing.assert_array_equal(
                            a_sub["discrete_action"], a_ref["discrete_action"]
                        )

    def test_generated_notebook_05_is_valid_and_compiles(self) -> None:
        nb = build_plant_tuning_notebook.build_notebook()
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for cell in code_cells:
            src = "".join(cell["source"])
            compile(src, f"cell-{cell['id']}", "exec")

    def test_submission_cli_with_plant_config_file_generates_valid_notebook(self) -> None:
        with TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "plant_config.json"
            out_nb = Path(tmp) / "04_submission_custom.ipynb"
            out_py = Path(tmp) / "04_submission_custom.py"
            PLANT_PRESETS["sensor_band_worst_zone"].save(cfg_path)

            build_submission_policy.main([
                "--plant-config",
                str(cfg_path),
                "--model-sha256",
                "v2",
                "--output",
                str(out_nb),
                "--policy-output",
                str(out_py),
            ])
            self.assertTrue(out_nb.is_file())
            self.assertTrue(out_py.is_file())
            nb_data = json.loads(out_nb.read_text(encoding="utf-8"))
            self.assertEqual(len(nb_data["cells"]), 3)
            policy_cell = "".join(nb_data["cells"][1]["source"])
            self.assertIn("EMBEDDED_PLANT_CONFIG", policy_cell)
            self.assertIn(build_submission_policy.DEFAULT_RIDGE_V2_SHA256, policy_cell)
            for idx, cell in enumerate(nb_data["cells"]):
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), f"sub-cell-{idx}", "exec")


if __name__ == "__main__":
    unittest.main()
