"""Unit tests for Gen-3 Thermal Load rollout collector, Residual-Load Ridge (V5-B), and Zone Ridge (V5-A)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import build_thermal_ridge_notebooks
from smart_buildings.learning.rollout_dataset import find_collection, load_collection
from smart_buildings.learning.thermal_ridge import (
    DEFAULT_MIN_MODEL_UPDATES,
    RESIDUAL_MODEL_KIND,
    THERMAL_TEACHER_POLICY_KEY,
    ZONE_MODEL_KIND,
    InstrumentedThermalTeacher,
    ResidualLoadRidgeModel,
    build_residual_thermal_load_policy_class,
    build_thermal_submission_policy_class,
    build_thermal_zone_ridge_policy_class,
    canonical_config_sha256,
    collect_thermal_rollouts,
    detect_model_kind,
    run_thermal_ridge_evaluation,
    sha256_file,
    train_thermal_ridge_suite,
)
from smart_buildings.learning.thermal_teacher import (
    THERMAL_TEACHER_CONFIG,
    AdaptivePlantConfig,
    FastThermalLoadPolicy,
)
from smart_buildings.learning.zone_baseline import (
    FEATURE_NAMES_V1,
    RidgeModel,
    ZoneFeatureEncoder,
)

DAMPER = "supply_air_damper_percentage_command"
REHEAT = "reheat_valve_percentage_command"


def make_non_alpha_thermal_metadata() -> dict:
    """Fixture with 3 zones in non-alphabetical AHU order: ahu_1 -> (room_10, room_2), ahu_2 -> (room_1).

    `FastThermalLoadPolicy.zones` order is [VAV_10, VAV_2, VAV_1] while
    `ZoneFeatureEncoder.zones` alphabetical order is ('VAV_1', 'VAV_10', 'VAV_2').
    """
    vavs = ("VAV_10", "VAV_2", "VAV_1")
    fields: list[str] = []
    for vav in vavs:
        fields.extend(
            [
                f"{vav}_zone_air_temperature_sensor",
                f"{vav}_zone_air_heating_temperature_setpoint_sensor",
                f"{vav}_zone_air_cooling_temperature_setpoint_sensor",
                f"{vav}_{DAMPER}",
                f"{vav}_{REHEAT}",
                f"{vav}_supply_air_flowrate_setpoint",
            ]
        )
    for ahu_id in ("ahu_1", "ahu_2"):
        fields.extend(
            [
                f"ahs_{ahu_id}_outside_air_temperature_sensor",
                f"ahs_{ahu_id}_supply_air_temperature_sensor",
                f"ahs_{ahu_id}_supervisor_run_command",
            ]
        )
    fields.extend(
        [
            "hws_supply_water_temperature_sensor",
            "comfort_mode_now",
            "comfort_mode_soon",
            "num_occupants",
            "hod_sin_000",
            "hod_cos_000",
            "dow_sin_000",
            "dow_cos_000",
        ]
    )
    return {
        "observation_field_names": fields,
        "zone_action_indices": {
            "VAV_10": {DAMPER: 8, REHEAT: 9},
            "VAV_2": {DAMPER: 10, REHEAT: 11},
            "VAV_1": {DAMPER: 12, REHEAT: 13},
        },
        "n_continuous_action": 14,
        "n_discrete_action": 3,
        "ahu_zone_assignments": {
            "ahu_1": ["room_10", "room_2"],
            "ahu_2": ["room_1"],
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


def make_thermal_observations(meta: dict, steps: int = 36, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    obs = np.zeros((steps, len(meta["observation_field_names"])), dtype=np.float32)
    t = np.arange(steps, dtype=np.float64)
    for col, name in enumerate(meta["observation_field_names"]):
        if name.endswith("zone_air_temperature_sensor"):
            # Normalized around 295K with std=5K -> realistic 291K..299K swings
            obs[:, col] = (0.3 * np.sin(t / 3.0 + col) + rng.normal(0.0, 0.25, size=steps)).astype(
                np.float32
            )
        elif name.endswith("heating_temperature_setpoint_sensor"):
            obs[:, col] = 294.15
        elif name.endswith("cooling_temperature_setpoint_sensor"):
            obs[:, col] = 297.15
        elif name.endswith(DAMPER) or name.endswith(REHEAT):
            obs[:, col] = rng.uniform(-0.8, 0.8, size=steps).astype(np.float32)
        elif name.endswith("supply_air_flowrate_setpoint"):
            obs[:, col] = rng.uniform(0.1, 0.8, size=steps).astype(np.float32)
        elif name.endswith("outside_air_temperature_sensor"):
            # Raw Kelvin (~278K..302K) matching real Smart Buildings simulator OAT
            obs[:, col] = (290.0 + 10.0 * np.cos(t / 5.0)).astype(np.float32)
        elif name.endswith("supply_air_temperature_sensor"):
            obs[:, col] = rng.uniform(-0.5, 0.5, size=steps).astype(np.float32)
        elif name.endswith("supervisor_run_command"):
            obs[:, col] = 1.0
        elif name == "hws_supply_water_temperature_sensor":
            obs[:, col] = 312.0
        elif name == "comfort_mode_now":
            obs[:, col] = (t % 10 >= 4).astype(np.float32)
        elif name == "comfort_mode_soon":
            obs[:, col] = (t % 10 >= 3).astype(np.float32)
        elif name == "num_occupants":
            obs[:, col] = np.where(t % 10 >= 4, 20.0, 0.0).astype(np.float32)
        elif name == "hod_sin_000":
            obs[:, col] = np.sin(2.0 * np.pi * t / 24.0).astype(np.float32)
        elif name == "hod_cos_000":
            obs[:, col] = np.cos(2.0 * np.pi * t / 24.0).astype(np.float32)
        elif name == "dow_sin_000":
            obs[:, col] = np.sin(2.0 * np.pi * t / 168.0).astype(np.float32)
        elif name == "dow_cos_000":
            obs[:, col] = np.cos(2.0 * np.pi * t / 168.0).astype(np.float32)
    return obs


def write_gen3_rollout_fixture(
    root: Path,
    *,
    scenarios: tuple[tuple[str, str], ...] = (
        ("building_train_1", "fairbanks_1"),
        ("building_train_5", "phoenix_1"),
    ),
    steps: int = 36,
    min_model_updates: int = 4,
) -> tuple[Path, dict]:
    meta = make_non_alpha_thermal_metadata()
    cfg = AdaptivePlantConfig(**THERMAL_TEACHER_CONFIG)
    cfg_sha = canonical_config_sha256(cfg)
    root.mkdir(parents=True, exist_ok=True)
    eval_sha = hashlib.sha256(b"official-eval").hexdigest()

    action_fields = [{"device": "plant", "setpoint": "unused"} for _ in range(meta["n_continuous_action"])]
    for dev, mapping in meta["zone_action_indices"].items():
        for field, idx in mapping.items():
            action_fields[idx] = {"device": dev, "setpoint": field}

    for ep_idx, (building, weather) in enumerate(scenarios):
        obs = make_thermal_observations(meta, steps=steps, seed=100 + ep_idx)
        teacher = InstrumentedThermalTeacher(meta, action_spec=None, config=cfg)
        cont_actions = np.zeros((steps, meta["n_continuous_action"]), dtype=np.float32)
        disc_actions = np.zeros((steps, meta["n_discrete_action"]), dtype=np.int32)
        for t in range(steps):
            act = teacher.get_action(obs[t])
            cont_actions[t] = act["continuous_action"]
            disc_actions[t] = act["discrete_action"]
        residuals = teacher.compute_thermal_residuals(min_model_updates=min_model_updates)
        rewards = -np.linspace(0.008, 0.015, steps, dtype=np.float64)

        folder = root / building / weather / THERMAL_TEACHER_POLICY_KEY
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "rollout.npz",
            observations=obs,
            continuous_actions=cont_actions,
            discrete_actions=disc_actions,
            rewards=rewards,
            step=np.arange(steps, dtype=np.int64),
            terminated=np.zeros(steps, dtype=bool),
            truncated=np.zeros(steps, dtype=bool),
        )
        np.savez_compressed(folder / "thermal_residuals.npz", **residuals)
        rollout_meta = {
            "schema_version": 1,
            "building": building,
            "weather": weather,
            "policy_key": THERMAL_TEACHER_POLICY_KEY,
            "policy_name": THERMAL_TEACHER_POLICY_KEY,
            "num_steps": steps,
            "requested_steps": steps,
            "teacher_config_sha256": cfg_sha,
            "building_metadata": meta,
            "action_fields": {"continuous_actions": action_fields},
            "source": {"evaluate_sha256": eval_sha},
        }
        (folder / "rollout_metadata.json").write_text(json.dumps(rollout_meta), encoding="utf-8")
        (folder / "summary.json").write_text(
            json.dumps(
                {
                    "total_steps": steps,
                    "total_reward": float(rewards.sum()),
                    "total_normalized_productivity_regret": -0.002 * steps,
                    "total_normalized_energy_cost": 0.005 * steps,
                    "total_normalized_carbon_emission": 0.004 * steps,
                }
            ),
            encoding="utf-8",
        )
        (folder / "timeseries.csv").write_text(
            "reward,occupancy\n" + "".join(f"{r!r},10\n" for r in rewards.tolist()),
            encoding="utf-8",
            newline="\n",
        )
    return root, meta


class ThermalRidgeTests(unittest.TestCase):
    def test_instrumented_teacher_is_bit_for_bit_identical_and_recovers_exact_residual(self) -> None:
        meta = make_non_alpha_thermal_metadata()
        obs = make_thermal_observations(meta, steps=40, seed=7)
        cfg = AdaptivePlantConfig(**THERMAL_TEACHER_CONFIG)

        ref = FastThermalLoadPolicy(meta, action_spec=None, config=cfg)
        inst = InstrumentedThermalTeacher(meta, action_spec=None, config=cfg)
        self.assertEqual(inst.policy_zone_ids, ("VAV_10", "VAV_2", "VAV_1"))
        self.assertEqual(inst.encoder_zone_ids, ("VAV_1", "VAV_10", "VAV_2"))

        for t in range(len(obs)):
            a_ref = ref.get_action(obs[t])
            a_inst = inst.get_action(obs[t])
            np.testing.assert_array_equal(a_inst["continuous_action"], a_ref["continuous_action"])
            np.testing.assert_array_equal(a_inst["discrete_action"], a_ref["discrete_action"])

        # Synthetic exact recovery test: overwrite temp_k[t+2] = pred_t2[t] + r_true / (1 + b*g)
        # Note policy order is [VAV_10, VAV_2, VAV_1]; encoder order is [VAV_1, VAV_10, VAV_2].
        r_true_policy = np.array([-0.60, 0.25, 0.40], dtype=np.float64)
        t_check = 25
        inst._trace_temp_k[t_check + 2] = (
            inst._trace_pred_t2_k[t_check]
            + r_true_policy / inst._trace_one_plus_bg[t_check]
        )
        residuals = inst.compute_thermal_residuals(min_model_updates=12)
        self.assertEqual(tuple(residuals["zone_ids"].tolist()), ("VAV_1", "VAV_10", "VAV_2"))
        self.assertTrue(bool(residuals["valid_mask"][t_check]))
        self.assertFalse(bool(residuals["valid_mask"][0]))
        self.assertFalse(bool(residuals["valid_mask"][-1]))
        self.assertFalse(bool(residuals["valid_mask"][-2]))
        # Expected in encoder alphabetical order: (VAV_1=0.40, VAV_10=-0.60, VAV_2=0.25)
        np.testing.assert_allclose(
            residuals["r_free_target"][t_check],
            np.array([0.40, -0.60, 0.25], dtype=np.float32),
            atol=1e-5,
        )

    def test_residual_load_ridge_model_4way_clip_and_npz_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        n = 400
        x = rng.normal(size=(n, len(FEATURE_NAMES_V1)))
        oat_idx = FEATURE_NAMES_V1.index("outdoor_temperature_c")
        comf_idx = FEATURE_NAMES_V1.index("comfort_now")
        occ_idx = FEATURE_NAMES_V1.index("occupancy_signal")

        # Double-scaled simulator OAT (~2800..3100) + comfort split -> 4 regimes with distinct slopes
        comf = (np.arange(n) % 2).astype(np.float64)
        warm = ((np.arange(n) // 2) % 2).astype(np.float64)
        x[:, comf_idx] = comf
        x[:, oat_idx] = np.where(warm > 0.5, rng.uniform(2980.0, 3100.0, n), rng.uniform(2800.0, 2900.0, n))
        regime = (2 * comf + warm).astype(int)
        slopes = np.array([-0.4, 0.3, 0.5, -0.5])
        biases = np.array([-0.2, 0.1, 0.3, -0.3])
        y = slopes[regime] * x[:, occ_idx] + biases[regime]

        m_global = ResidualLoadRidgeModel.fit(
            x, y, alpha=1.0, feature_version="zone-v1", regime_mode="none", max_delta_k=0.75
        )
        m_4way = ResidualLoadRidgeModel.fit(
            x,
            y,
            alpha=1.0,
            feature_version="zone-v1",
            regime_mode="comfort_hc",
            max_delta_k=0.75,
            residual_scale=0.8,
            min_model_updates=12,
        )
        self.assertEqual(m_4way.regime_counts, (100, 100, 100, 100))
        mae_global = float(np.mean(np.abs(m_global.predict_raw(x) - y)))
        mae_4way = float(np.mean(np.abs(m_4way.predict_raw(x) - y)))
        self.assertLess(mae_4way, mae_global * 0.15)

        # Predict must strictly respect [-max_delta_k, +max_delta_k]
        x_ood = x.copy()
        x_ood[:, occ_idx] = 1e4
        preds_ood = m_4way.predict(x_ood)
        self.assertTrue(np.all(np.abs(preds_ood) <= 0.75 + 1e-12))

        cloned = m_4way.clone_with_inference_params(max_delta_k=0.40, residual_scale=0.50)
        self.assertAlmostEqual(cloned.max_delta_k, 0.40)
        self.assertAlmostEqual(cloned.residual_scale, 0.50)
        self.assertTrue(np.all(np.abs(cloned.predict(x_ood)) <= 0.40 + 1e-12))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "thermal_residual_ridge.npz"
            m_4way.save(p)
            self.assertEqual(detect_model_kind(p), RESIDUAL_MODEL_KIND)
            reloaded = ResidualLoadRidgeModel.load(p)
            self.assertEqual(reloaded.feature_version, "zone-v1")
            self.assertEqual(reloaded.regime_mode, "comfort_hc")
            self.assertAlmostEqual(reloaded.max_delta_k, 0.75)
            self.assertAlmostEqual(reloaded.residual_scale, 0.8)
            self.assertEqual(reloaded.min_model_updates, 12)
            np.testing.assert_array_equal(reloaded.predict(x), m_4way.predict(x))

    def test_v5b_residual_policy_zero_scale_parity_and_exact_zone_aligned_correction(self) -> None:
        meta = make_non_alpha_thermal_metadata()
        obs = make_thermal_observations(meta, steps=30, seed=11)
        cfg = AdaptivePlantConfig(**THERMAL_TEACHER_CONFIG)
        enc = ZoneFeatureEncoder(meta, feature_version="zone-v1")
        feats = enc.transform(obs)  # (30, 3, 18), zones=('VAV_1', 'VAV_10', 'VAV_2')

        # Build a residual model predicting constant +0.45 K for all zones
        x_all = feats.reshape(-1, len(FEATURE_NAMES_V1))
        y_const = np.full(len(x_all), 0.45, dtype=np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "thermal_residual_ridge.npz"
            ResidualLoadRidgeModel.fit(
                x_all,
                y_const,
                alpha=1e-3,
                feature_version="zone-v1",
                regime_mode="none",
                max_delta_k=0.75,
                residual_scale=1.0,
                min_model_updates=12,
            ).save(model_path)

            # 1) residual_scale=0.0 must match FastThermalLoadPolicy bit-for-bit on every step
            ref = FastThermalLoadPolicy(meta, action_spec=None, config=cfg)
            cls_zero = build_residual_thermal_load_policy_class(
                model_path=model_path,
                teacher_config=cfg,
                residual_scale_override=0.0,
                policy_name="v5b_zero",
            )
            pol_zero = cls_zero(meta, action_spec=None)
            for t in range(len(obs)):
                a_ref = ref.get_action(obs[t])
                a_zero = pol_zero.get_action(obs[t])
                np.testing.assert_array_equal(a_zero["continuous_action"], a_ref["continuous_action"])
                np.testing.assert_array_equal(a_zero["discrete_action"], a_ref["discrete_action"])
            self.assertEqual(pol_zero.prediction_steps, 0)
            self.assertEqual(pol_zero.fallback_steps, 0)

            # 2) Nonzero scale + warmup gating: inactive before model_updates==12, active after
            cls_pos = build_residual_thermal_load_policy_class(
                model_path=model_path,
                teacher_config=cfg,
                residual_scale_override=0.5,
                policy_name="v5b_pos",
            )
            pol_pos = cls_pos(meta, action_spec=None)
            for t in range(20):
                pol_pos.get_action(obs[t])
                diff = pol_pos.diagnostic["free_corrected"] - pol_pos.diagnostic["free"]
                if pol_pos.model_updates < 12:
                    np.testing.assert_allclose(diff, 0.0, atol=1e-12)
                else:
                    # 0.5 * (+0.45 K) = +0.225 K on every zone
                    np.testing.assert_allclose(diff, 0.225, atol=1e-3)
            self.assertGreater(pol_pos.prediction_steps, 0)
            self.assertEqual(pol_pos.fallback_steps, 0)

            # 3) Zone-specific residual alignment across non-alphabetical AHU zones:
            # Make zone_temperature_c directly identify each zone uniquely on step 0
            obs_distinct = obs[:1].copy()
            # In meta: VAV_10 is col 0, VAV_2 is col 6, VAV_1 is col 12
            obs_distinct[0, 0] = -1.0   # VAV_10: cold (-5K) -> T_c ~ 16.85
            obs_distinct[0, 6] = 0.0    # VAV_2:  mid  (0K)  -> T_c ~ 21.85
            obs_distinct[0, 12] = 1.0   # VAV_1:  hot  (+5K) -> T_c ~ 26.85
            f_d = enc.transform(obs_distinct)[0]  # order: (VAV_1, VAV_10, VAV_2)
            # Fit linear residual = +0.1 * (zone_temperature_c - 21.85)
            # Expected: VAV_1 -> +0.5, VAV_10 -> -0.5, VAV_2 -> 0.0
            x_lin = np.repeat(f_d, 20, axis=0)
            y_lin = 0.1 * (x_lin[:, 0] - 21.85)
            p_zone_align = Path(tmp) / "align.npz"
            ResidualLoadRidgeModel.fit(
                x_lin,
                y_lin,
                alpha=1e-6,
                feature_version="zone-v1",
                regime_mode="none",
                max_delta_k=1.0,
                residual_scale=1.0,
                min_model_updates=0,
            ).save(p_zone_align)
            cls_align = build_residual_thermal_load_policy_class(
                model_path=p_zone_align, teacher_config=cfg
            )
            pol_align = cls_align(meta, action_spec=None)
            pol_align.get_action(obs_distinct[0])
            # Policy zone order is [VAV_10, VAV_2, VAV_1] -> expected shift [-0.5, 0.0, +0.5]
            shift = pol_align.diagnostic["free_corrected"] - pol_align.diagnostic["free"]
            np.testing.assert_allclose(shift, np.array([-0.5, 0.0, 0.5]), atol=1e-3)

    def test_v5a_zone_ridge_overrides_zones_and_syncs_rls_history(self) -> None:
        meta = make_non_alpha_thermal_metadata()
        obs = make_thermal_observations(meta, steps=10, seed=5)
        enc = ZoneFeatureEncoder(meta, feature_version="zone-v1")
        x = enc.transform(obs).reshape(-1, len(FEATURE_NAMES_V1))
        y = np.tile([-0.35, 0.65], (len(x), 1))
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "zone_ridge.npz"
            RidgeModel.fit(x, y, alpha=1.0, feature_version="zone-v1", regime_mode="comfort_hc").save(
                model_path
            )
            self.assertEqual(detect_model_kind(model_path), ZONE_MODEL_KIND)
            cls = build_thermal_zone_ridge_policy_class(
                model_path=model_path, policy_name="v5a_test"
            )
            pol = cls(meta, action_spec=None)
            for t in range(4):
                act = pol.get_action(obs[t])
                zone_vals = act["continuous_action"][pol.encoder.action_indices]
                np.testing.assert_allclose(zone_vals, np.tile([-0.35, 0.65], (3, 1)), atol=1e-4)
                # Causal RLS sync: history[-1] MUST contain the Ridge-applied continuous_action
                np.testing.assert_array_equal(
                    pol.history[-1][0]["continuous_action"], act["continuous_action"]
                )
            self.assertEqual(pol.prediction_steps, 4)
            self.assertEqual(pol.fallback_steps, 0)
            pol.reset()
            self.assertEqual(pol.prediction_steps, 0)
            self.assertEqual(len(pol.history), 0)

    def test_collect_thermal_rollouts_rejects_holdout_and_caches_completed_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                collect_thermal_rollouts(
                    comp_dir=root,
                    output_dir=root / "out",
                    scenarios=[("building_train_7", "fairbanks_7")],
                    steps=10,
                )

            calls: list[tuple[str, str]] = []

            def fake_runner(
                *,
                comp_path,
                out_path,
                building,
                weather,
                steps,
                seed,
                teacher_config,
                teacher_config_sha,
                min_model_updates,
                clip_target_k,
            ):
                calls.append((building, weather))
                write_gen3_rollout_fixture(
                    out_path,
                    scenarios=((building, weather),),
                    steps=steps,
                    min_model_updates=min_model_updates,
                )
                return {
                    "building": building,
                    "weather": weather,
                    "steps": steps,
                    "seed": seed,
                    "total_reward": -0.01 * steps,
                    "mean_reward": -0.01,
                    "score": 0.01,
                    "comfort_regret": 0.002,
                    "energy_cost": 0.005,
                    "carbon_emission": 0.003,
                    "valid_residual_steps": max(0, steps - 6),
                    "residual_mae_k": 0.15,
                    "residual_rmse_k": 0.22,
                    "from_cache": False,
                }

            out_dir = root / "collected_thermal_train"
            rep1 = collect_thermal_rollouts(
                comp_dir=root,
                output_dir=out_dir,
                scenarios=[("building_train_1", "fairbanks_1"), ("building_train_5", "phoenix_1")],
                steps=24,
                min_model_updates=4,
                episode_runner=fake_runner,
            )
            self.assertEqual(len(calls), 2)
            self.assertTrue((out_dir / "teacher/best_config.json").is_file())
            self.assertTrue((out_dir / "teacher/thermal_load_policy.py").is_file())
            self.assertTrue((out_dir / "collection_summary.csv").is_file())
            self.assertEqual(rep1["num_scenarios"], 2)

            # Second call with resume=True must skip both cached episodes
            calls.clear()
            rep2 = collect_thermal_rollouts(
                comp_dir=root,
                output_dir=out_dir,
                scenarios=[("building_train_1", "fairbanks_1"), ("building_train_5", "phoenix_1")],
                steps=24,
                min_model_updates=4,
                resume=True,
                episode_runner=fake_runner,
            )
            self.assertEqual(len(calls), 0)
            self.assertTrue(all(ep["from_cache"] for ep in rep2["episodes"]))

    def test_end_to_end_train_eval_receipts_and_submission_autodispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, meta = write_gen3_rollout_fixture(
                root / "input/collected_thermal_train", steps=36, min_model_updates=4
            )
            found = find_collection(root / "input", expected_policy=THERMAL_TEACHER_POLICY_KEY)
            self.assertEqual(found, data_dir.resolve())
            manifest, eps = load_collection(
                found, expected_steps=36, expected_policy=THERMAL_TEACHER_POLICY_KEY
            )
            self.assertEqual(manifest["policy_key"], THERMAL_TEACHER_POLICY_KEY)
            self.assertEqual(len(eps), 2)

            specs = [
                {
                    "name": "v5a_zone_4way",
                    "kind": "zone",
                    "feature_version": "zone-v1",
                    "regime_mode": "comfort_hc",
                    "alpha": 100.0,
                },
                {
                    "name": "v5b_res_s050",
                    "kind": "residual",
                    "feature_version": "zone-v1",
                    "regime_mode": "comfort_hc",
                    "alpha": 100.0,
                    "max_delta_k": 0.50,
                    "residual_scale": 0.50,
                    "min_model_updates": 4,
                },
                {
                    "name": "v5b_res_s100_cached",
                    "kind": "residual",
                    "feature_version": "zone-v1",
                    "regime_mode": "comfort_hc",
                    "alpha": 100.0,
                    "max_delta_k": 0.75,
                    "residual_scale": 1.00,
                    "min_model_updates": 4,
                },
                {
                    "name": "v5b_res_v2lin",
                    "kind": "residual",
                    "feature_version": "zone-v2-linear",
                    "regime_mode": "comfort_hc",
                    "alpha": 100.0,
                    "max_delta_k": 0.50,
                    "residual_scale": 0.50,
                    "min_model_updates": 4,
                },
            ]
            train_out = train_thermal_ridge_suite(
                dataset_root=found,
                output_dir=root / "models",
                specs=specs,
                expected_steps=36,
                purge_steps=4,
            )
            self.assertEqual(len(train_out["models"]), 4)
            self.assertTrue((root / "models/training_summary.json").is_file())

            # Submission auto-dispatch for both V5-A and V5-B + strict SHA check
            obs = make_thermal_observations(meta, steps=6, seed=3)
            for name in ("v5a_zone_4way", "v5b_res_s050", "v5b_res_v2lin"):
                p = train_out["model_paths"][name]
                sha = sha256_file(p)
                sub_cls = build_thermal_submission_policy_class(
                    model_path=p, expected_model_sha256=sha
                )
                pol = sub_cls(meta, None)
                act = pol.get_action(obs[0])
                self.assertEqual(act["continuous_action"].shape, (meta["n_continuous_action"],))
                with self.assertRaises(ValueError):
                    build_thermal_submission_policy_class(
                        model_path=p, expected_model_sha256="0" * 64
                    )

            # Holdout evaluation with mock evaluator + receipts + leakage guard
            comp_dir = root / "comp"
            for b, w in (("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")):
                d = comp_dir / "smart_buildings/training_scenarios" / b / w
                d.mkdir(parents=True, exist_ok=True)
                (d / "config.gin").write_text("# dummy", encoding="utf-8")

            with self.assertRaises(ValueError):
                run_thermal_ridge_evaluation(
                    comp_dir=comp_dir,
                    candidates={"thermal_teacher": None},
                    output_dir=root / "eval_bad",
                    scenarios=[("building_train_1", "fairbanks_1")],
                    steps=10,
                )

            calls: list[tuple[str, str]] = []
            score_map = {
                "thermal_teacher": 0.0096,
                "v5a_zone_4way": 0.0102,
                "v5b_res_s050": 0.0089,
            }

            def fake_eval(ep_dir, scenario_dir, label, p_cls, steps):
                inst = p_cls(meta, None)
                inst.get_action(obs[0])
                calls.append((label, scenario_dir.name))
                sc = score_map[label]
                return {
                    "total_steps": steps,
                    "total_reward": -sc * steps,
                    "total_normalized_productivity_regret": -0.001 * steps,
                    "total_normalized_energy_cost": 0.005 * steps,
                    "total_normalized_carbon_emission": 0.003 * steps,
                }

            eval_out = root / "eval"
            cands = {
                "thermal_teacher": None,
                "v5a_zone_4way": train_out["model_paths"]["v5a_zone_4way"],
                "v5b_res_s050": train_out["model_paths"]["v5b_res_s050"],
            }
            rep = run_thermal_ridge_evaluation(
                comp_dir=comp_dir,
                candidates=cands,
                output_dir=eval_out,
                scenarios=[("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")],
                steps=288,
                evaluator=fake_eval,
            )
            self.assertEqual(len(calls), 6)
            self.assertEqual(rep["summaries"][0]["policy"], "v5b_res_s050")
            self.assertEqual(rep["summaries"][0]["wins_vs_teacher"], 2)
            self.assertLess(rep["summaries"][0]["delta_vs_teacher_pct"], 0.0)
            self.assertTrue((eval_out / "evaluation_summary.csv").is_file())
            self.assertTrue((eval_out / "evaluation_results.csv").is_file())
            self.assertTrue((eval_out / "evaluation_report.json").is_file())

            # Resume from receipts: 0 new calls
            calls.clear()
            run_thermal_ridge_evaluation(
                comp_dir=comp_dir,
                candidates=cands,
                output_dir=eval_out,
                scenarios=[("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")],
                steps=288,
                resume=True,
                evaluator=fake_eval,
            )
            self.assertEqual(len(calls), 0)

    def test_generated_gen3_notebooks_valid_and_compile(self) -> None:
        disk_paths = [
            (
                build_thermal_ridge_notebooks.COLLECT_NOTEBOOK_PATH,
                build_thermal_ridge_notebooks.build_collect_notebook(),
            ),
            (
                build_thermal_ridge_notebooks.TRAIN_EVAL_NOTEBOOK_PATH,
                build_thermal_ridge_notebooks.build_train_eval_notebook(),
            ),
            (
                build_thermal_ridge_notebooks.SUBMISSION_NOTEBOOK_PATH,
                build_thermal_ridge_notebooks.build_submission_notebook(),
            ),
        ]
        for path, expected_nb in disk_paths:
            self.assertTrue(path.is_file(), f"Missing generated notebook {path}")
            loaded_nb = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded_nb, expected_nb)
            self.assertEqual(loaded_nb["nbformat"], 4)
            for cell in loaded_nb["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), f"{path.name}:{cell['id']}", "exec")


if __name__ == "__main__":
    unittest.main()
