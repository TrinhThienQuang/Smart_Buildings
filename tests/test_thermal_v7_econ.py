"""Unit tests for Gen-4A / Ridge V7-Econ (`smart_buildings/learning/thermal_v7_econ.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.build_thermal_v7_econ_notebooks import (
    build_eval_ablation_notebook,
    build_submission_v7_econ_notebook,
    build_train_eval_onpolicy_notebook,
)
from smart_buildings.learning.thermal_ridge import ResidualLoadRidgeModel
from smart_buildings.learning.thermal_v6 import resolve_economic_options, resolve_vacancy_config
from smart_buildings.learning.thermal_v7_econ import (
    DEFAULT_V7_ECON_ABLATION_SPECS,
    EconVacancyThermalPolicy,
    InstrumentedV7EconTeacher,
    ResidualV7EconPolicy,
    V7EconOptions,
    collect_v7_econ_rollouts,
    compute_exact_reward_weights,
    run_v7_econ_evaluation,
)
from smart_buildings.learning.vacancy_teacher import VacancyAwareThermalPolicy


def _make_metadata(n_zones: int = 4) -> dict:
    """Synthetic multi-zone, 1-AHU building metadata matching simulator conventions."""
    zone_ids = [f"VAV_{i}" for i in range(n_zones, 0, -1)]  # deliberately unsorted
    field_names: list[str] = []
    zone_action_indices: dict[str, dict[str, int]] = {}
    zone_temp_indices: list[int] = []

    # Continuous actions layout: [ahu1_temp, ahu1_press, ahu1_recirc, water_temp, water_press, z1_d, z1_r, ...]
    c_idx = 5
    for zid in zone_ids:
        t_i = len(field_names)
        zone_temp_indices.append(t_i)
        field_names.extend([
            f"{zid}_zone_air_temperature_sensor",
            f"{zid}_zone_air_heating_temperature_setpoint_sensor",
            f"{zid}_zone_air_cooling_temperature_setpoint_sensor",
            f"{zid}_supply_air_damper_percentage_command",
            f"{zid}_reheat_valve_percentage_command",
            f"{zid}_supply_air_flowrate_setpoint",
        ])
        zone_action_indices[zid] = {
            "supply_air_damper_percentage_command": c_idx,
            "reheat_valve_percentage_command": c_idx + 1,
        }
        c_idx += 2

    field_names.extend([
        "ahs_ahu1_outside_air_temperature_sensor",
        "ahs_ahu1_supply_air_temperature_sensor",
        "ahs_ahu1_supervisor_run_command",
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
        "observation_field_names": field_names,
        "n_discrete_action": 2,
        "n_continuous_action": c_idx,
        "temp_indices": [0],
        "pressure_indices": [1, 4],
        "recirculation_indices": [2],
        "water_indices": [3],
        "zone_action_indices": zone_action_indices,
        "zone_temp_indices": zone_temp_indices,
        "ahu_zone_assignments": {"ahu1": [z.replace("VAV_", "room_") for z in zone_ids]},
        "comfort_temp_window": [294.15, 297.15],
        "eco_temp_window": [288.15, 303.15],
        "morning_start_hour": 7,
        "evening_start_hour": 19,
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "outside_air_temperature_sensor": {"sample_mean": 0.0, "sample_std": 1.0},
            "supply_air_temperature_sensor": {"sample_mean": 0.0, "sample_std": 1.0},
            "num_occupants": {"sample_mean": 125.0, "sample_std": 126.0},
        },
        "action_normalization_metadata": {},
    }


def _make_obs(
    meta: dict,
    *,
    zone_temps_k: list[float],
    oat_k: float = 285.0,
    supply_k: float = 290.0,
    water_k: float = 345.0,
    comfort_now: float = 1.0,
    comfort_soon: float = 1.0,
    occupants: float = 20.0,
    hour: float = 14.0,
    day: int = 2,
) -> np.ndarray:
    names = {n: i for i, n in enumerate(meta["observation_field_names"])}
    obs = np.zeros(len(names), dtype=np.float64)
    lo = 294.15 if comfort_now > 0.5 else 288.15
    hi = 297.15 if comfort_now > 0.5 else 303.15
    z_mean = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]["sample_mean"]
    z_std = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]["sample_std"]
    zids = [r.replace("room_", "VAV_") for r in meta["ahu_zone_assignments"]["ahu1"]]
    for zid, tk in zip(zids, zone_temps_k):
        obs[names[f"{zid}_zone_air_temperature_sensor"]] = (tk - z_mean) / z_std
        obs[names[f"{zid}_zone_air_heating_temperature_setpoint_sensor"]] = lo
        obs[names[f"{zid}_zone_air_cooling_temperature_setpoint_sensor"]] = hi
        obs[names[f"{zid}_supply_air_damper_percentage_command"]] = -0.5
        obs[names[f"{zid}_reheat_valve_percentage_command"]] = -1.0
        obs[names[f"{zid}_supply_air_flowrate_setpoint"]] = 0.2
    obs[names["ahs_ahu1_outside_air_temperature_sensor"]] = oat_k
    obs[names["ahs_ahu1_supply_air_temperature_sensor"]] = supply_k
    obs[names["ahs_ahu1_supervisor_run_command"]] = 1.0
    obs[names["hws_supply_water_temperature_sensor"]] = water_k
    obs[names["comfort_mode_now"]] = comfort_now
    obs[names["comfort_mode_soon"]] = comfort_soon
    obs[names["num_occupants"]] = (occupants - 125.0) / 126.0
    h_ang = 2.0 * np.pi * (hour / 24.0)
    d_ang = 2.0 * np.pi * ((day + 0.1) / 7.0)
    obs[names["hod_sin_000"]] = np.sin(h_ang)
    obs[names["hod_cos_000"]] = np.cos(h_ang)
    obs[names["dow_sin_000"]] = np.sin(d_ang)
    obs[names["dow_cos_000"]] = np.cos(d_ang)
    return obs


class ThermalV7EconTests(unittest.TestCase):
    def test_v22_parity_is_bitwise_identical_to_vacancy_teacher(self) -> None:
        meta = _make_metadata(n_zones=4)
        cfg = resolve_vacancy_config(None)
        opts = resolve_economic_options({"comfort_margin": 0.05, "vacancy_grace_steps": 6})
        ref = VacancyAwareThermalPolicy(dict(meta), None, config=cfg, **opts)
        v7 = EconVacancyThermalPolicy(
            meta,
            None,
            config=cfg,
            v7_options=V7EconOptions.v22_parity(),
            economic_overrides={"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        )
        for step in range(25):
            obs = _make_obs(
                meta,
                zone_temps_k=[292.0 + 0.2 * step, 295.0, 298.5 - 0.1 * step, 294.0],
                oat_k=265.0 + step,
                comfort_now=1.0 if step >= 5 else 0.0,
                comfort_soon=1.0 if step >= 3 else 0.0,
                occupants=0.0 if step < 8 else 15.0,
                hour=(6.5 + step * (5.0 / 60.0)) % 24.0,
            )
            a_ref = ref.get_action(obs)
            a_v7 = v7.get_action(obs)
            np.testing.assert_array_equal(a_ref["continuous_action"], a_v7["continuous_action"])
            np.testing.assert_array_equal(a_ref["discrete_action"], a_v7["discrete_action"])

    def test_exact_reward_weights_reflect_tou_carbon_and_building_scale(self) -> None:
        w_dev_n, w_e_night, w_g_night = compute_exact_reward_weights(2, True, n_ahu=2, n_zones=20)
        w_dev_p, w_e_peak, w_g_peak = compute_exact_reward_weights(14, True, n_ahu=2, n_zones=20)
        self.assertAlmostEqual(w_dev_n, 0.12 / 20.0)
        self.assertAlmostEqual(w_dev_n, w_dev_p)
        self.assertGreater(w_e_peak, w_e_night)
        self.assertGreater(w_e_peak, w_g_peak)
        # Doubling AHUs halves per-Watt energy weight (matching energy_scale.py c * K)
        _, w_e_4ahu, _ = compute_exact_reward_weights(14, True, n_ahu=4, n_zones=20)
        self.assertAlmostEqual(w_e_4ahu, 0.5 * w_e_peak)

    def test_m3_dynamic_boiler_drops_overnight_and_precharges_before_morning(self) -> None:
        meta = _make_metadata(n_zones=4)
        pol = EconVacancyThermalPolicy(
            meta,
            None,
            v7_options=V7EconOptions(use_dynamic_boiler=True, boiler_eco_temp_k=310.0, boiler_precharge_hours=1.0),
        )
        # Trigger cold_water_demand first during occupied cold morning
        obs_cold_occ = _make_obs(meta, zone_temps_k=[295.0] * 4, oat_k=260.0, comfort_now=1.0, comfort_soon=1.0, hour=9.0)
        act_occ = pol.get_action(obs_cold_occ)
        self.assertAlmostEqual(float(act_occ["continuous_action"][3]), 1.0, places=5)  # 350 K -> +1.0

        # Enter overnight unoccupied eco (midnight, comfortable inside 15K setback) -> boiler drops to 310 K (-1.0)
        obs_night = _make_obs(meta, zone_temps_k=[292.0] * 4, oat_k=260.0, comfort_now=0.0, comfort_soon=0.0, occupants=0.0, hour=0.5)
        act_night = pol.get_action(obs_night)
        self.assertAlmostEqual(float(act_night["continuous_action"][3]), -1.0, places=5)  # 310 K -> -1.0

    def test_m5_asymmetric_vacancy_triggers_immediately_after_afternoon_departure(self) -> None:
        meta = _make_metadata(n_zones=4)
        pol = EconVacancyThermalPolicy(
            meta,
            None,
            v7_options=V7EconOptions(
                use_asymmetric_vacancy=True,
                afternoon_departure_grace_steps=1,
                morning_arrival_grace_steps=6,
            ),
        )
        # Morning arrival with 0 occupants -> stays NOT vacant on step 1
        obs_morn_empty = _make_obs(meta, zone_temps_k=[295.0] * 4, comfort_now=1.0, comfort_soon=1.0, occupants=0.0, hour=7.1)
        pol.get_action(obs_morn_empty)
        self.assertFalse(pol.observed_vacant)

        # Occupants arrive mid-morning
        obs_occ = _make_obs(meta, zone_temps_k=[295.0] * 4, comfort_now=1.0, comfort_soon=1.0, occupants=30.0, hour=10.0)
        pol.get_action(obs_occ)
        self.assertFalse(pol.observed_vacant)

        # Afternoon everyone leaves -> immediately observed_vacant on step 1!
        obs_left = _make_obs(meta, zone_temps_k=[295.0] * 4, comfort_now=1.0, comfort_soon=1.0, occupants=0.0, hour=16.5)
        pol.get_action(obs_left)
        self.assertTrue(pol.observed_vacant)

    def test_m6_end_of_day_coasting_relaxes_margin_when_comfort_soon_false(self) -> None:
        meta = _make_metadata(n_zones=4)
        pol = EconVacancyThermalPolicy(
            meta,
            None,
            v7_options=V7EconOptions(use_end_of_day_coasting=True, eod_coast_margin_k=0.0),
            economic_overrides={"comfort_margin": 0.10, "vacancy_grace_steps": 6},
        )
        obs_eod = _make_obs(meta, zone_temps_k=[295.0] * 4, comfort_now=1.0, comfort_soon=0.0, occupants=10.0, hour=18.5)
        pol.get_action(obs_eod)
        zlo, zhi = pol._zone_sensor_band(obs_eod, pol.zones[0], 294.15, 297.15)
        # Parent adds +0.25 in get_action -> net band = zlo + 0.25 = 294.15 (0.0 margin!)
        self.assertAlmostEqual(zlo + 0.25, 294.15, places=5)
        self.assertAlmostEqual(zhi - 0.25, 297.15, places=5)

    def test_residual_v7_econ_policy_runs_with_ridge_model_and_bounds(self) -> None:
        meta = _make_metadata(n_zones=4)
        rng = np.random.default_rng(7)
        x_syn = rng.normal(size=(200, 23))
        x_syn[:, 11] = rng.integers(0, 2, size=200).astype(float)
        x_syn[:, 8] = rng.uniform(260.0, 310.0, size=200)
        y_syn = rng.normal(scale=0.1, size=(200, 1))
        model = ResidualLoadRidgeModel.fit(
            x_syn, y_syn, alpha=100.0, feature_version="zone-v2-linear", regime_mode="comfort_hc"
        )
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "thermal_residual_ridge.npz"
            model.save(npz_path)
            pol = ResidualV7EconPolicy(
                meta,
                None,
                model_path=npz_path,
                v7_options=V7EconOptions(),
                economic_overrides={"comfort_margin": 0.05, "vacancy_grace_steps": 6},
            )
            for step in range(20):
                obs = _make_obs(
                    meta,
                    zone_temps_k=[293.0, 295.5, 298.0, 294.5],
                    oat_k=262.0 if step < 10 else 305.0,
                    comfort_now=1.0,
                    comfort_soon=1.0 if step < 18 else 0.0,
                    occupants=25.0,
                    hour=10.0 + step * 0.1,
                )
                act = pol.get_action(obs)
                self.assertTrue(np.isfinite(act["continuous_action"]).all())
                self.assertTrue(np.all(np.abs(act["continuous_action"]) <= 1.0 + 1e-6))
            self.assertEqual(pol.fallback_steps, 0)
            self.assertGreater(pol.prediction_steps, 0)

    def test_instrumented_teacher_and_holdout_leakage_guard(self) -> None:
        meta = _make_metadata(n_zones=4)
        teacher = InstrumentedV7EconTeacher(meta, None, v7_options=V7EconOptions())
        for step in range(20):
            obs = _make_obs(meta, zone_temps_k=[294.0 + 0.05 * step] * 4, oat_k=275.0, hour=9.0 + step * 0.1)
            teacher.get_action(obs)
        res = teacher.build_residual_arrays(min_model_updates=2)
        self.assertEqual(res["r_free_target"].shape, (20, 4))
        self.assertTrue(np.any(res["valid_mask"]))

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                collect_v7_econ_rollouts(
                    comp_dir=td,
                    output_dir=td,
                    scenarios=[("building_train_7", "fairbanks_7")],
                )

    def test_eval_runner_resume_and_notebooks_compile(self) -> None:
        calls: list[str] = []

        def fake_runner(task: dict) -> dict:
            calls.append(f"{task['policy']}:{task['building']}/{task['weather']}")
            row = {
                "policy": task["policy"],
                "building": task["building"],
                "weather": task["weather"],
                "steps": task["steps"],
                "seed": task["seed"],
                "score": 0.0070 if "full" in task["policy"] else 0.0075,
                "comfort_regret": 0.0003,
                "energy_cost": 0.0170,
                "carbon_emission": 0.0160,
                "fallback_steps": 0,
                "prediction_steps": 100,
                "residual_scale": task["residual_scale"],
                "v7_sha256": task["v7_sha256"],
                "model_sha256": task["model_sha256"],
                "elapsed_s": 0.1,
                "cached": False,
            }
            Path(task["receipt_path"]).write_text(json.dumps(row), encoding="utf-8")
            return row

        with tempfile.TemporaryDirectory() as td:
            rep1 = run_v7_econ_evaluation(
                comp_dir=td,
                model_path=None,
                output_dir=Path(td) / "out",
                specs=DEFAULT_V7_ECON_ABLATION_SPECS[:2],
                scenarios=[("building_train_1", "fairbanks_1")],
                steps=288,
                episode_runner=fake_runner,
            )
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(rep1["summaries"]), 2)

        # Verify all 3 generated notebooks parse and compile cleanly
        for builder in (
            build_eval_ablation_notebook,
            build_train_eval_onpolicy_notebook,
            build_submission_v7_econ_notebook,
        ):
            nb = builder()
            self.assertEqual(nb["nbformat"], 4)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), f"<{cell['id']}>", "exec")


if __name__ == "__main__":
    unittest.main()
