"""Unit tests for Ridge V7.1 Unified upgrades (M1+, M9 AlignedBand, M10 DeepHeating/OptimumStart, M8-Cool)."""

from __future__ import annotations

import unittest
import numpy as np

from smart_buildings.learning.thermal_v6 import resolve_economic_options, resolve_vacancy_config
from smart_buildings.learning.thermal_v7_econ import EconVacancyThermalPolicy, V7EconOptions
from smart_buildings.learning.thermal_v7_mpc import (
    DEFAULT_V71_HOLDOUT_TOP4_SPECS,
    DEFAULT_V71_UNIFIED_EVAL_SPECS,
    RidgeV7MPCPolicy,
    V7MPCOptions,
)
from smart_buildings.learning.vacancy_teacher import VacancyAwareThermalPolicy
from tests.test_thermal_v7_econ import _make_metadata, _make_obs


class ThermalV71UnifiedTests(unittest.TestCase):
    def test_v22_parity_still_bitwise_identical_with_v71_fields(self) -> None:
        meta = _make_metadata(n_zones=4)
        cfg = resolve_vacancy_config(None)
        opts = resolve_economic_options({"comfort_margin": 0.05, "vacancy_grace_steps": 6})
        ref = VacancyAwareThermalPolicy(dict(meta), None, config=cfg, **opts)
        v71 = EconVacancyThermalPolicy(
            meta,
            None,
            config=cfg,
            v7_options=V7EconOptions.v22_parity(),
            economic_overrides={"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        )
        for step in range(20):
            obs = _make_obs(
                meta,
                zone_temps_k=[291.5 + 0.15 * step, 294.5, 298.0 - 0.1 * step, 293.0],
                oat_k=260.0 + step,
                comfort_now=1.0 if step >= 6 else 0.0,
                comfort_soon=1.0 if step >= 3 else 0.0,
                occupants=0.0 if step < 8 else 20.0,
                hour=(6.5 + step * (5.0 / 60.0)) % 24.0,
            )
            a_ref = ref.get_action(obs)
            a_v71 = v71.get_action(obs)
            np.testing.assert_array_equal(a_ref["continuous_action"], a_v71["continuous_action"])
            np.testing.assert_array_equal(a_ref["discrete_action"], a_v71["discrete_action"])

    def test_m9_aligned_band_fixes_1step_opening_and_closing_lag(self) -> None:
        meta = _make_metadata(n_zones=4)
        pol = EconVacancyThermalPolicy(
            meta,
            None,
            v7_options=V7EconOptions.v71_clean(use_aligned_band=True, use_deep_heating_recovery=False),
            economic_overrides={"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        )
        names = {n: i for i, n in enumerate(meta["observation_field_names"])}

        # Steady occupied steps to learn per-zone comfort offsets (0.0 here)
        for h in (10.0, 10.1):
            obs = _make_obs(meta, zone_temps_k=[295.0] * 4, comfort_now=1.0, comfort_soon=1.0, hour=h)
            pol.get_action(obs)

        # Closing transition: comfort_now flips 1 -> 0, but sensor STILL reports stale comfort [294.15, 297.15]
        obs_close = _make_obs(meta, zone_temps_k=[295.0] * 4, comfort_now=0.0, comfort_soon=0.0, occupants=0.0, hour=19.0)
        for zid in ("VAV_1", "VAV_2", "VAV_3", "VAV_4"):
            obs_close[names[f"{zid}_zone_air_heating_temperature_setpoint_sensor"]] = 294.15
            obs_close[names[f"{zid}_zone_air_cooling_temperature_setpoint_sensor"]] = 297.15
        pol.get_action(obs_close)
        zlo_c, zhi_c = pol._zone_sensor_band(obs_close, pol.zones[0], 288.15, 303.15)
        # Aligned to eco window (288.15 - 15 = 273.15, 303.15 + 15 = 318.15)
        self.assertAlmostEqual(zlo_c, 288.15 - 15.0, places=5)
        self.assertAlmostEqual(zhi_c, 303.15 + 15.0, places=5)

        # Steady eco step
        obs_eco = _make_obs(meta, zone_temps_k=[290.0] * 4, comfort_now=0.0, comfort_soon=0.0, occupants=0.0, hour=22.0)
        pol.get_action(obs_eco)

        # Opening transition: comfort_now flips 0 -> 1, but sensor STILL reports stale eco [288.15, 303.15]
        obs_open = _make_obs(meta, zone_temps_k=[293.0] * 4, comfort_now=1.0, comfort_soon=1.0, occupants=10.0, hour=7.0)
        for zid in ("VAV_1", "VAV_2", "VAV_3", "VAV_4"):
            obs_open[names[f"{zid}_zone_air_heating_temperature_setpoint_sensor"]] = 288.15
            obs_open[names[f"{zid}_zone_air_cooling_temperature_setpoint_sensor"]] = 303.15
        pol.get_action(obs_open)
        zlo_o, zhi_o = pol._zone_sensor_band(obs_open, pol.zones[0], 294.15, 297.15)
        # Parent adds +0.25/-0.25 -> net band [294.20, 297.10]
        self.assertAlmostEqual(zlo_o + 0.25, 294.20, places=5)
        self.assertAlmostEqual(zhi_o - 0.25, 297.10, places=5)

    def test_m10_deep_heating_setback_and_adaptive_optimum_start(self) -> None:
        meta = _make_metadata(n_zones=4)
        pol = EconVacancyThermalPolicy(
            meta,
            None,
            v7_options=V7EconOptions.v71_clean(
                use_aligned_band=True,
                use_deep_heating_recovery=True,
                deep_heating_setback_k=30.0,
                heat_ramp_rate_k_per_hr=8.5,
                heat_lead_hours=0.15,
                adaptive_comfort_soon_heat=True,
            ),
            economic_overrides={"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        )
        # Trigger opening_phase learning causally via a comfort_soon step at hour=6.0 -> opening_phase=7.0
        obs_learn = _make_obs(meta, zone_temps_k=[290.0] * 4, oat_k=255.0, comfort_now=0.0, comfort_soon=1.0, occupants=0.0, hour=6.0, day=1)
        pol.get_action(obs_learn)
        self.assertIsNotNone(pol.opening_phase)

        # Overnight (hour=1.0, not preparing): floor drops to 288.15 - 30.0 = 258.15 K
        obs_night = _make_obs(meta, zone_temps_k=[270.0] * 4, oat_k=250.0, comfort_now=0.0, comfort_soon=0.0, occupants=0.0, hour=1.0, day=2)
        pol.get_action(obs_night)
        zlo_n, _ = pol._zone_sensor_band(obs_night, pol.zones[0], 288.15, 303.15)
        self.assertAlmostEqual(zlo_n, 288.15 - 30.0, places=4)

        # Morning recovery at rem=1.0h (comfort_soon=1): adaptive optimum start does NOT hard-snap to 294.20 K yet!
        obs_soon = _make_obs(meta, zone_temps_k=[290.0] * 4, oat_k=275.0, comfort_now=0.0, comfort_soon=1.0, occupants=0.0, hour=6.0, day=2)
        pol.get_action(obs_soon)
        zlo_s, _ = pol._zone_sensor_band(obs_soon, pol.zones[0], 288.15, 303.15)
        # Effective lower bound = zlo_s + 0.1 = 294.20 - 8.5 * (1.0 - 0.15) = 286.975 K (< 290 K -> Denver stays OFF!)
        self.assertAlmostEqual(zlo_s + 0.1, 294.20 - 8.5 * 0.85, places=2)

        # Close to opening (rem=0.10h <= heat_lead_hours=0.15h): hits full target 294.20 K right on time
        obs_near = _make_obs(meta, zone_temps_k=[293.5] * 4, oat_k=255.0, comfort_now=0.0, comfort_soon=1.0, occupants=0.0, hour=6.9, day=2)
        pol.get_action(obs_near)
        zlo_near, _ = pol._zone_sensor_band(obs_near, pol.zones[0], 288.15, 303.15)
        self.assertAlmostEqual(zlo_near + 0.1, 294.20, places=2)

        # Causal holiday detection: rem=0.5h (< 0.90) yet comfort_soon is still 0 -> stays at deep eco floor!
        obs_hol = _make_obs(meta, zone_temps_k=[275.0] * 4, oat_k=255.0, comfort_now=0.0, comfort_soon=0.0, occupants=0.0, hour=6.5, day=2)
        pol.get_action(obs_hol)
        zlo_hol, _ = pol._zone_sensor_band(obs_hol, pol.zones[0], 288.15, 303.15)
        self.assertAlmostEqual(zlo_hol, 288.15 - 30.0, places=4)

    def test_m8_cool_is_dormant_in_cold_winter_and_active_in_warm_climate(self) -> None:
        meta = _make_metadata(n_zones=4)
        v7_opts = V7EconOptions.v71_clean()
        mpc_cool = V7MPCOptions.v71_cooling_only(mpc_blend=0.85, mpc_precool_max_depth_k=2.4)
        econ_ov = {"comfort_margin": 0.05, "vacancy_grace_steps": 6}

        pol_cold_mpc = RidgeV7MPCPolicy(meta, None, v7_options=v7_opts, mpc_options=mpc_cool, economic_overrides=econ_ov)
        pol_cold_ref = RidgeV7MPCPolicy(
            meta, None, v7_options=v7_opts, mpc_options=V7MPCOptions.disabled(), economic_overrides=econ_ov
        )
        # In cold & mild-transition climates (OAT = 294 K < 297.15 K = 24 C), cooling-only MPC must be 100% dormant!
        for step in range(12):
            obs = _make_obs(meta, zone_temps_k=[293.0, 294.0, 294.5, 293.5], oat_k=294.0, hour=8.0 + step * 0.1)
            a_mpc = pol_cold_mpc.get_action(obs)
            a_ref = pol_cold_ref.get_action(obs)
            np.testing.assert_array_equal(a_mpc["continuous_action"], a_ref["continuous_action"])
            np.testing.assert_array_equal(a_mpc["discrete_action"], a_ref["discrete_action"])
        self.assertEqual(pol_cold_mpc._mpc_replan_calls, 0)

        # In warm climate (OAT = 304 K > 297.15 K), cooling-only MPC replans actively and outputs valid actions
        pol_warm = RidgeV7MPCPolicy(meta, None, v7_options=v7_opts, mpc_options=mpc_cool, economic_overrides=econ_ov)
        for step in range(12):
            obs = _make_obs(meta, zone_temps_k=[296.0, 296.8, 297.2, 295.8], oat_k=304.0, hour=10.0 + step * 0.1)
            act = pol_warm.get_action(obs)
            self.assertTrue(np.isfinite(act["continuous_action"]).all())
            self.assertTrue(np.all(np.abs(act["continuous_action"]) <= 1.0 + 1e-6))
        self.assertEqual(pol_warm._mpc_replan_calls, 4)

    def test_v71_unified_eval_specs_are_valid_and_unique(self) -> None:
        names = [s["name"] for s in DEFAULT_V71_UNIFIED_EVAL_SPECS]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[0], "v6_baseline_ref")
        self.assertGreaterEqual(len(names), 7)

        top4_names = [s["name"] for s in DEFAULT_V71_HOLDOUT_TOP4_SPECS]
        self.assertEqual(len(top4_names), 4)
        self.assertEqual(top4_names[0], "v6_baseline_ref")
        self.assertEqual(len(top4_names), len(set(top4_names)))

    def test_v71_unified_notebooks_compile_cleanly(self) -> None:
        from scripts.build_thermal_v71_unified_notebooks import (
            build_eval_v71_unified_notebook,
            build_submission_v71_unified_notebook,
            build_train_onpolicy_v71_notebook,
        )

        for builder in (
            build_eval_v71_unified_notebook,
            build_train_onpolicy_v71_notebook,
            build_submission_v71_unified_notebook,
        ):
            nb = builder()
            self.assertEqual(nb["nbformat"], 4)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), f"<{cell['id']}>", "exec")

    def test_v71_onpolicy_train_and_mh_pipeline_end_to_end(self) -> None:
        import json
        from pathlib import Path
        import tempfile
        from smart_buildings.learning.thermal_v7_econ import (
            V7_ECON_POLICY_KEY,
            train_v7_econ_residual_ridge,
        )
        from smart_buildings.learning.thermal_v7_mpc import (
            run_v7_mpc_evaluation,
            train_multi_horizon_residual_ridge,
        )

        meta = _make_metadata(n_zones=4)
        n_steps = 80
        rng = np.random.default_rng(19)
        obs_arr = np.stack(
            [
                _make_obs(
                    meta,
                    zone_temps_k=[293.0 + float(rng.normal(0, 0.5)) for _ in range(4)],
                    oat_k=280.0 + 10.0 * np.sin(2.0 * np.pi * t / 48.0),
                    comfort_now=1.0 if (t % 24) >= 8 else 0.0,
                    comfort_soon=1.0 if (t % 24) >= 6 else 0.0,
                    hour=(t * 5.0 / 60.0) % 24.0,
                )
                for t in range(n_steps)
            ],
            axis=0,
        )
        rewards = np.full(n_steps, -0.01, dtype=np.float64)
        actions_c = np.zeros((n_steps, meta["n_continuous_action"]), dtype=np.float32)
        actions_d = np.zeros((n_steps, meta["n_discrete_action"]), dtype=np.int32)
        r_free = rng.normal(scale=0.05, size=(n_steps, 4)).astype(np.float32)
        valid = np.ones(n_steps, dtype=bool)
        valid[:4] = False

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "collected_v7_econ_train"
            ep_dir = root / "building_train_1" / "fairbanks_1" / V7_ECON_POLICY_KEY
            ep_dir.mkdir(parents=True, exist_ok=True)
            sorted_zids = sorted(meta["zone_action_indices"])
            cont_fields = [{"device": f"plant_{i}", "setpoint": "sp"} for i in range(meta["n_continuous_action"])]
            for zid, mapping in meta["zone_action_indices"].items():
                for sp, idx in mapping.items():
                    cont_fields[idx] = {"device": zid, "setpoint": sp}
            np.savez(
                ep_dir / "rollout.npz",
                observations=obs_arr.astype(np.float32),
                continuous_actions=actions_c,
                discrete_actions=actions_d,
                rewards=rewards.astype(np.float64),
                step=np.arange(n_steps, dtype=np.int64),
                terminated=np.zeros(n_steps, dtype=bool),
                truncated=np.zeros(n_steps, dtype=bool),
            )
            np.savez(
                ep_dir / "thermal_residuals.npz",
                zone_ids=np.array(sorted_zids),
                r_free_target=r_free,
                valid_mask=valid,
            )
            (ep_dir / "rollout_metadata.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "building": "building_train_1",
                        "weather": "fairbanks_1",
                        "policy_key": V7_ECON_POLICY_KEY,
                        "num_steps": n_steps,
                        "requested_steps": n_steps,
                        "building_metadata": meta,
                        "action_fields": {"continuous_actions": cont_fields, "discrete_actions": []},
                    }
                ),
                encoding="utf-8",
            )
            (ep_dir / "summary.json").write_text(
                json.dumps({"total_steps": n_steps, "total_reward": float(rewards.astype(np.float64).sum())}),
                encoding="utf-8",
            )
            ts_lines = ["step,reward,occupancy"] + [f"{i},{float(rewards[i]):.10f},10.0" for i in range(n_steps)]
            (ep_dir / "timeseries.csv").write_text("\n".join(ts_lines) + "\n", encoding="utf-8")
            (root / "collection_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "policy": V7_ECON_POLICY_KEY,
                        "episodes": [
                            {
                                "building": "building_train_1",
                                "weather": "fairbanks_1",
                                "policy": V7_ECON_POLICY_KEY,
                                "steps": n_steps,
                                "relative_directory": f"building_train_1/fairbanks_1/{V7_ECON_POLICY_KEY}",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            r1 = train_v7_econ_residual_ridge(
                rollouts_dir=root,
                output_dir=Path(td) / "models_1step",
                expected_steps=n_steps,
                alpha=100.0,
                purge_steps=4,
                stride=1,
            )
            self.assertTrue(Path(r1["model_path"]).is_file())
            self.assertIn("mae", r1["val_metrics"])

            r2 = train_multi_horizon_residual_ridge(
                rollouts_dir=root,
                output_dir=Path(td) / "model_mh",
                expected_policy=V7_ECON_POLICY_KEY,
                expected_steps=n_steps,
                horizons_steps=(2, 4, 6, 8),
                alpha=100.0,
                purge_steps=4,
                stride=1,
            )
            self.assertTrue(Path(r2["model_path"]).is_file())
            self.assertIn("h2", r2["per_horizon_metrics"])

            seen_mh: dict[str, str | None] = {}

            def fake_runner(task: dict) -> dict:
                seen_mh[task["policy"]] = task["mh_model_path"]
                row = {
                    "policy": task["policy"],
                    "building": task["building"],
                    "weather": task["weather"],
                    "steps": task["steps"],
                    "seed": task["seed"],
                    "score": 0.0069 if task["mh_model_path"] else 0.0070,
                    "comfort_regret": 0.0001,
                    "energy_cost": 0.018,
                    "carbon_emission": 0.016,
                    "fallback_steps": 0,
                    "mpc_replan_calls": 10,
                    "v7_sha256": task["v7_sha256"],
                    "mpc_sha256": task["mpc_sha256"],
                    "model_sha256": task["model_sha256"],
                    "elapsed_s": 0.1,
                    "cached": False,
                }
                Path(task["receipt_path"]).write_text(json.dumps(row), encoding="utf-8")
                return row

            specs = [
                {"name": "no_mh", "use_model": True, "use_multi_horizon": False, "v7_options": V7EconOptions.v71_clean().to_dict(), "mpc_options": V7MPCOptions.v71_cooling_only().to_dict()},
                {"name": "with_mh", "use_model": True, "use_multi_horizon": True, "v7_options": V7EconOptions.v71_clean().to_dict(), "mpc_options": V7MPCOptions.v71_cooling_only().to_dict()},
            ]
            run_v7_mpc_evaluation(
                comp_dir=td,
                model_path=r1["model_path"],
                multi_horizon_model_path=r2["model_path"],
                output_dir=Path(td) / "eval_out",
                specs=specs,
                scenarios=[("building_train_7", "phoenix_3")],
                steps=n_steps,
                episode_runner=fake_runner,
            )
            self.assertIsNone(seen_mh["no_mh"])
            self.assertIsNotNone(seen_mh["with_mh"])


if __name__ == "__main__":
    unittest.main()
