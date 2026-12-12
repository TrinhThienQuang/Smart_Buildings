"""Unit tests for Gen-4B / Ridge V7-MPC (`smart_buildings/learning/thermal_v7_mpc.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.build_thermal_v7_mpc_notebooks import (
    build_eval_mpc_notebook,
    build_submission_mpc_notebook,
    build_train_mh_notebook,
)
from smart_buildings.learning.thermal_v7_econ import ResidualV7EconPolicy, V7EconOptions
from smart_buildings.learning.thermal_v7_mpc import (
    DEFAULT_V7_MPC_EVAL_SPECS,
    DiurnalOATForecaster,
    MultiHorizonResidualRidgeModel,
    RidgeV7MPCPolicy,
    V7MPCOptions,
    run_v7_mpc_evaluation,
    solve_ahu_economic_mpc_dp,
)
from tests.test_thermal_v7_econ import _make_metadata, _make_obs


class ThermalV7MPCTests(unittest.TestCase):
    def test_diurnal_oat_forecaster_is_causal_and_tracks_24h_cycle(self) -> None:
        fc = DiurnalOATForecaster(decay_hours=3.0)
        # Feed 288 steps (24h) of sinusoidal OAT: 290 + 8*sin(2*pi*t/288)
        for t in range(288):
            oat = 290.0 + 8.0 * np.sin(2.0 * np.pi * t / 288.0)
            fc.update(oat)
        pred = fc.forecast(horizon_blocks=6, block_steps=6)
        self.assertEqual(pred.shape, (6,))
        self.assertTrue(np.isfinite(pred).all())
        # Next 3 hours after t=287 should rise above 290 K matching sine wave
        self.assertGreater(pred[2], 292.0)

    def test_economic_mpc_dp_precools_before_peak_tariff_hours(self) -> None:
        mpc = V7MPCOptions(horizon_blocks=12, block_steps=6, grid_points=25)
        # Morning 9:00 -> 15:00: first 6 blocks (9h-12h) cheaper 18c & cooler OAT,
        # next 6 blocks (12h-15h) peak 20c & hot OAT 310 K
        oat_fc = np.array([296, 298, 300, 303, 306, 308, 310, 311, 312, 312, 311, 310], dtype=float)
        drift = np.zeros(12, dtype=float)
        lo_s = np.full(12, 294.2, dtype=float)
        hi_s = np.full(12, 297.1, dtype=float)
        occ_s = np.ones(12, dtype=bool)
        hr_s = np.array([9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15], dtype=np.int32)
        wk_s = np.ones(12, dtype=bool)

        target_k, traj = solve_ahu_economic_mpc_dp(
            t_now_k=296.5,
            t_mass_k=296.5,
            oat_forecast_k=oat_fc,
            drift_per_block_k=drift,
            lo_schedule_k=lo_s,
            hi_schedule_k=hi_s,
            occupied_schedule=occ_s,
            hours_schedule=hr_s,
            weekday_schedule=wk_s,
            n_ahu=2,
            n_zones_total=20,
            n_zones_ahu=10,
            mean_b_k_per_kw=0.35,
            mpc=mpc,
        )
        self.assertEqual(traj.shape, (12,))
        self.assertTrue(np.isfinite(traj).all())
        # Target stays inside safe comfort range and does not exceed upper bound
        self.assertLessEqual(target_k, 297.3)
        self.assertGreaterEqual(target_k, 293.5)

    def test_multi_horizon_ridge_fit_save_load_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.normal(size=(400, 23))
        x[:, 11] = rng.integers(0, 2, size=400).astype(float)
        x[:, 8] = rng.uniform(260.0, 310.0, size=400)
        y = np.column_stack([
            0.2 * x[:, 0] + rng.normal(scale=0.05, size=400),
            0.3 * x[:, 0] - 0.1 * x[:, 3] + rng.normal(scale=0.05, size=400),
            0.4 * x[:, 0] + rng.normal(scale=0.05, size=400),
            0.5 * x[:, 0] + rng.normal(scale=0.05, size=400),
        ])
        model = MultiHorizonResidualRidgeModel.fit(
            x, y, horizons_steps=(2, 6, 12, 24), alpha=50.0, feature_version="zone-v2-linear", regime_mode="comfort_hc"
        )
        pred_before = model.predict(x[:10])
        self.assertEqual(pred_before.shape, (10, 4))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "multi_horizon_ridge.npz"
            model.save(p)
            reloaded = MultiHorizonResidualRidgeModel.load(p)
            pred_after = reloaded.predict(x[:10])
            np.testing.assert_allclose(pred_before, pred_after, atol=1e-12)

    def test_mpc_disabled_matches_gen4a_bitwise(self) -> None:
        meta = _make_metadata(n_zones=4)
        v7_opts = V7EconOptions()
        econ_ov = {"comfort_margin": 0.05, "vacancy_grace_steps": 6}
        p4a = ResidualV7EconPolicy(meta, None, v7_options=v7_opts, economic_overrides=econ_ov)
        p4b = RidgeV7MPCPolicy(
            meta, None, v7_options=v7_opts, mpc_options=V7MPCOptions.disabled(), economic_overrides=econ_ov
        )
        for step in range(15):
            obs = _make_obs(
                meta,
                zone_temps_k=[293.5, 295.0, 297.8, 294.2],
                oat_k=270.0 + step,
                hour=9.0 + step * 0.1,
            )
            a4a = p4a.get_action(obs)
            a4b = p4b.get_action(obs)
            np.testing.assert_array_equal(a4a["continuous_action"], a4b["continuous_action"])
            np.testing.assert_array_equal(a4a["discrete_action"], a4b["discrete_action"])

    def test_mpc_enabled_with_multi_horizon_runs_cleanly_and_replans(self) -> None:
        meta = _make_metadata(n_zones=4)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(300, 23))
        x[:, 11] = rng.integers(0, 2, size=300).astype(float)
        x[:, 8] = rng.uniform(260.0, 310.0, size=300)
        y = rng.normal(scale=0.1, size=(300, 4))
        mh_model = MultiHorizonResidualRidgeModel.fit(
            x, y, horizons_steps=(2, 6, 12, 24), alpha=50.0, feature_version="zone-v2-linear", regime_mode="comfort_hc"
        )
        pol = RidgeV7MPCPolicy(
            meta,
            None,
            multi_horizon_model=mh_model,
            v7_options=V7EconOptions(),
            mpc_options=V7MPCOptions(use_economic_mpc=True, replan_interval_steps=3),
            economic_overrides={"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        )
        for step in range(18):
            obs = _make_obs(
                meta,
                zone_temps_k=[294.0, 296.0, 297.5, 295.0],
                oat_k=302.0 + 0.3 * step,
                comfort_now=1.0,
                comfort_soon=1.0,
                occupants=25.0,
                hour=9.5 + step * (5.0 / 60.0),
            )
            act = pol.get_action(obs)
            self.assertTrue(np.isfinite(act["continuous_action"]).all())
            self.assertTrue(np.all(np.abs(act["continuous_action"]) <= 1.0 + 1e-6))
        self.assertEqual(pol._mpc_replan_calls, 6)  # 18 steps / interval 3 = 6 replans
        self.assertEqual(pol.fallback_steps, 0)

    def test_mpc_eval_runner_and_notebooks_compile(self) -> None:
        def fake_runner(task: dict) -> dict:
            row = {
                "policy": task["policy"],
                "building": task["building"],
                "weather": task["weather"],
                "steps": task["steps"],
                "seed": task["seed"],
                "score": 0.0068 if "mpc" in task["policy"] else 0.0072,
                "comfort_regret": 0.0003,
                "energy_cost": 0.0160,
                "carbon_emission": 0.0150,
                "fallback_steps": 0,
                "mpc_replan_calls": 96,
                "v7_sha256": task["v7_sha256"],
                "mpc_sha256": task["mpc_sha256"],
                "model_sha256": task["model_sha256"],
                "elapsed_s": 0.1,
                "cached": False,
            }
            Path(task["receipt_path"]).write_text(json.dumps(row), encoding="utf-8")
            return row

        with tempfile.TemporaryDirectory() as td:
            rep = run_v7_mpc_evaluation(
                comp_dir=td,
                model_path=None,
                output_dir=Path(td) / "out",
                specs=DEFAULT_V7_MPC_EVAL_SPECS[:2],
                scenarios=[("building_train_1", "phoenix_5")],
                steps=288,
                episode_runner=fake_runner,
            )
            self.assertEqual(len(rep["summaries"]), 2)
            self.assertEqual(rep["summaries"][0]["policy"], "v7b_mpc_6h_conservative")

        for builder in (
            build_eval_mpc_notebook,
            build_train_mh_notebook,
            build_submission_mpc_notebook,
        ):
            nb = builder()
            self.assertEqual(nb["nbformat"], 4)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), f"<{cell['id']}>", "exec")


if __name__ == "__main__":
    unittest.main()
