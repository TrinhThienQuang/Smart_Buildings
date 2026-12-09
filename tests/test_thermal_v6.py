"""Unit tests for Gen-3.5 / Ridge V6 Vacancy Zero-Shot & On-Policy Residual-Load pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import build_thermal_v6_notebooks
from smart_buildings.learning.rollout_dataset import find_collection, load_collection
from smart_buildings.learning.thermal_ridge import ResidualLoadRidgeModel, sha256_file
from smart_buildings.learning.thermal_v6 import (
    VACANCY_TEACHER_POLICY_KEY,
    InstrumentedVacancyTeacher,
    build_residual_vacancy_policy_class,
    build_vacancy_teacher_policy_class,
    canonical_options_sha256,
    collect_vacancy_rollouts,
    resolve_economic_options,
    run_v6_vacancy_evaluation,
    train_v6_onpolicy_ridge_suite,
)
from smart_buildings.learning.vacancy_teacher import (
    VACANCY_ECONOMIC_OPTIONS,
    VACANCY_TEACHER_CONFIG,
    AdaptivePlantConfig,
    VacancyAwareThermalPolicy,
)
from smart_buildings.learning.zone_baseline import FEATURE_NAMES_V1, ZoneFeatureEncoder
from tests.test_thermal_ridge import (
    make_non_alpha_thermal_metadata,
    make_thermal_observations,
)


def write_v6_vacancy_rollout_fixture(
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
    cfg = AdaptivePlantConfig(**VACANCY_TEACHER_CONFIG)
    opts_sha = canonical_options_sha256(cfg, VACANCY_ECONOMIC_OPTIONS)
    root.mkdir(parents=True, exist_ok=True)
    eval_sha = hashlib.sha256(b"official-eval-v6").hexdigest()

    action_fields = [
        {"device": "plant", "setpoint": "unused"} for _ in range(meta["n_continuous_action"])
    ]
    for dev, mapping in meta["zone_action_indices"].items():
        for field, idx in mapping.items():
            action_fields[idx] = {"device": dev, "setpoint": field}

    for ep_idx, (building, weather) in enumerate(scenarios):
        obs = make_thermal_observations(meta, steps=steps, seed=200 + ep_idx)
        teacher = InstrumentedVacancyTeacher(meta, action_spec=None, config=cfg)
        cont_actions = np.zeros((steps, meta["n_continuous_action"]), dtype=np.float32)
        disc_actions = np.zeros((steps, meta["n_discrete_action"]), dtype=np.int32)
        for t in range(steps):
            act = teacher.get_action(obs[t])
            cont_actions[t] = act["continuous_action"]
            disc_actions[t] = act["discrete_action"]
        residuals = teacher.compute_thermal_residuals(min_model_updates=min_model_updates)
        rewards = -np.linspace(0.006, 0.011, steps, dtype=np.float64)

        folder = root / building / weather / VACANCY_TEACHER_POLICY_KEY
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
            "policy_key": VACANCY_TEACHER_POLICY_KEY,
            "policy_name": VACANCY_TEACHER_POLICY_KEY,
            "num_steps": steps,
            "requested_steps": steps,
            "teacher_options_sha256": opts_sha,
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
                    "total_normalized_productivity_regret": -0.001 * steps,
                    "total_normalized_energy_cost": 0.004 * steps,
                    "total_normalized_carbon_emission": 0.003 * steps,
                }
            ),
            encoding="utf-8",
        )
        (folder / "timeseries.csv").write_text(
            "reward,occupancy\n" + "".join(f"{r!r},8\n" for r in rewards.tolist()),
            encoding="utf-8",
            newline="\n",
        )
    return root, meta


class ThermalV6VacancyTests(unittest.TestCase):
    def test_instrumented_vacancy_teacher_is_bit_for_bit_and_recovers_exact_residual(self) -> None:
        meta = make_non_alpha_thermal_metadata()
        obs = make_thermal_observations(meta, steps=40, seed=17)
        # Force a sustained empty-comfort window (steps 15..30) to exercise vacancy logic
        comf_col = meta["observation_field_names"].index("comfort_mode_now")
        occ_col = meta["observation_field_names"].index("num_occupants")
        obs[15:30, comf_col] = 1.0
        obs[15:30, occ_col] = 0.0

        cfg = AdaptivePlantConfig(**VACANCY_TEACHER_CONFIG)
        ref = VacancyAwareThermalPolicy(meta, action_spec=None, config=cfg, **VACANCY_ECONOMIC_OPTIONS)
        inst = InstrumentedVacancyTeacher(meta, action_spec=None, config=cfg)

        for t in range(len(obs)):
            a_ref = ref.get_action(obs[t])
            a_inst = inst.get_action(obs[t])
            np.testing.assert_array_equal(a_inst["continuous_action"], a_ref["continuous_action"])
            np.testing.assert_array_equal(a_inst["discrete_action"], a_ref["discrete_action"])
        self.assertEqual(inst.observed_vacant, ref.observed_vacant)

        # Synthetic exact residual check with non-alphabetical zones [VAV_10, VAV_2, VAV_1]
        r_true_policy = np.array([-0.45, 0.30, 0.55], dtype=np.float64)
        t_check = 22
        inst._trace_temp_k[t_check + 2] = (
            inst._trace_pred_t2_k[t_check] + r_true_policy / inst._trace_one_plus_bg[t_check]
        )
        residuals = inst.compute_thermal_residuals(min_model_updates=12)
        self.assertEqual(tuple(residuals["zone_ids"].tolist()), ("VAV_1", "VAV_10", "VAV_2"))
        self.assertTrue(bool(residuals["valid_mask"][t_check]))
        np.testing.assert_allclose(
            residuals["r_free_target"][t_check],
            np.array([0.55, -0.45, 0.30], dtype=np.float32),
            atol=1e-5,
        )

    def test_residual_vacancy_policy_zero_scale_parity_zone_alignment_and_econ_overrides(self) -> None:
        meta = make_non_alpha_thermal_metadata()
        obs = make_thermal_observations(meta, steps=30, seed=23)
        cfg = AdaptivePlantConfig(**VACANCY_TEACHER_CONFIG)
        enc = ZoneFeatureEncoder(meta, feature_version="zone-v1")
        feats = enc.transform(obs)
        x_all = feats.reshape(-1, len(FEATURE_NAMES_V1))
        y_const = np.full(len(x_all), 0.40, dtype=np.float64)

        with self.assertRaises(ValueError):
            resolve_economic_options({"unknown_param": 1})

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

            # 1) scale=0.0 matches VacancyAwareThermalPolicy bit-for-bit on every step
            ref = VacancyAwareThermalPolicy(meta, None, config=cfg, **VACANCY_ECONOMIC_OPTIONS)
            cls_zero = build_residual_vacancy_policy_class(
                model_path=model_path,
                teacher_config=cfg,
                residual_scale_override=0.0,
                policy_name="v6_zero",
            )
            pol_zero = cls_zero(meta, None)
            for t in range(len(obs)):
                a_ref = ref.get_action(obs[t])
                a_zero = pol_zero.get_action(obs[t])
                np.testing.assert_array_equal(a_zero["continuous_action"], a_ref["continuous_action"])
                np.testing.assert_array_equal(a_zero["discrete_action"], a_ref["discrete_action"])
            self.assertEqual(pol_zero.prediction_steps, 0)
            self.assertEqual(pol_zero.fallback_steps, 0)

            # 2) Economic overrides (grace=6, margin=0.05) + warmup gating + residual injection
            cls_tuned = build_residual_vacancy_policy_class(
                model_path=model_path,
                teacher_config=cfg,
                economic_overrides={"vacancy_grace_steps": 6, "comfort_margin": 0.05},
                residual_scale_override=0.5,
                policy_name="v6_tuned",
            )
            pol_tuned = cls_tuned(meta, None)
            self.assertEqual(pol_tuned.vacancy_grace_steps, 6)
            self.assertAlmostEqual(pol_tuned.comfort_margin, 0.05)
            for t in range(20):
                pol_tuned.get_action(obs[t])
                diff = pol_tuned.last_free_corrected - pol_tuned.last_free_raw
                if pol_tuned.model_updates < 12:
                    np.testing.assert_allclose(diff, 0.0, atol=1e-12)
                else:
                    np.testing.assert_allclose(diff, 0.20, atol=1e-3)
            self.assertGreater(pol_tuned.prediction_steps, 0)
            self.assertEqual(pol_tuned.fallback_steps, 0)

            # 3) Non-alphabetical zone alignment: [VAV_10, VAV_2, VAV_1] vs encoder (VAV_1, VAV_10, VAV_2)
            obs_d = obs[:1].copy()
            obs_d[0, 0] = -1.0   # VAV_10 -> -0.5K shift
            obs_d[0, 6] = 0.0    # VAV_2  ->  0.0K shift
            obs_d[0, 12] = 1.0   # VAV_1  -> +0.5K shift
            f_d = enc.transform(obs_d)[0]
            x_lin = np.repeat(f_d, 20, axis=0)
            y_lin = 0.1 * (x_lin[:, 0] - 21.85)
            p_align = Path(tmp) / "align_v6.npz"
            ResidualLoadRidgeModel.fit(
                x_lin,
                y_lin,
                alpha=1e-6,
                feature_version="zone-v1",
                regime_mode="none",
                max_delta_k=1.0,
                residual_scale=1.0,
                min_model_updates=0,
            ).save(p_align)
            pol_align = build_residual_vacancy_policy_class(model_path=p_align, teacher_config=cfg)(
                meta, None
            )
            pol_align.get_action(obs_d[0])
            shift = pol_align.last_free_corrected - pol_align.last_free_raw
            np.testing.assert_allclose(shift, np.array([-0.5, 0.0, 0.5]), atol=1e-3)

    def test_collect_vacancy_rollouts_leakage_guard_and_cache_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                collect_vacancy_rollouts(
                    comp_dir=root,
                    output_dir=root / "out",
                    scenarios=[("building_train_8", "phoenix_4")],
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
                economic_overrides,
                options_sha,
                min_model_updates,
                clip_target_k,
            ):
                calls.append((building, weather))
                write_v6_vacancy_rollout_fixture(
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
                    "total_reward": -0.008 * steps,
                    "mean_reward": -0.008,
                    "score": 0.008,
                    "comfort_regret": 0.001,
                    "energy_cost": 0.004,
                    "carbon_emission": 0.003,
                    "valid_residual_steps": max(0, steps - 6),
                    "residual_mae_k": 0.02,
                    "residual_rmse_k": 0.06,
                    "from_cache": False,
                }

            out_dir = root / "collected_v6_vacancy_train"
            rep1 = collect_vacancy_rollouts(
                comp_dir=root,
                output_dir=out_dir,
                scenarios=[("building_train_1", "fairbanks_1"), ("building_train_5", "phoenix_1")],
                steps=24,
                min_model_updates=4,
                episode_runner=fake_runner,
            )
            self.assertEqual(len(calls), 2)
            self.assertTrue((out_dir / "teacher/best_config.json").is_file())
            self.assertTrue((out_dir / "teacher/economic_options.json").is_file())
            self.assertTrue((out_dir / "teacher/vacancy_teacher.py").is_file())
            self.assertEqual(rep1["num_scenarios"], 2)

            calls.clear()
            rep2 = collect_vacancy_rollouts(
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

    def test_onpolicy_train_and_v6_eval_receipts_and_teacher_reference_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, meta = write_v6_vacancy_rollout_fixture(
                root / "input/collected_v6_vacancy_train", steps=36, min_model_updates=4
            )
            found = find_collection(root / "input", expected_policy=VACANCY_TEACHER_POLICY_KEY)
            self.assertEqual(found, data_dir.resolve())
            manifest, eps = load_collection(
                found, expected_steps=36, expected_policy=VACANCY_TEACHER_POLICY_KEY
            )
            self.assertEqual(manifest["policy_key"], VACANCY_TEACHER_POLICY_KEY)
            self.assertEqual(len(eps), 2)

            train_specs = [
                {
                    "name": "v6op_v1_s100",
                    "feature_version": "zone-v1",
                    "regime_mode": "comfort_hc",
                    "alpha": 100.0,
                    "max_delta_k": 0.75,
                    "residual_scale": 1.0,
                    "min_model_updates": 4,
                },
                {
                    "name": "v6op_v2lin_s100",
                    "feature_version": "zone-v2-linear",
                    "regime_mode": "comfort_hc",
                    "alpha": 100.0,
                    "max_delta_k": 0.75,
                    "residual_scale": 1.0,
                    "min_model_updates": 4,
                },
            ]
            train_out = train_v6_onpolicy_ridge_suite(
                dataset_root=found,
                output_dir=root / "models",
                specs=train_specs,
                expected_steps=36,
                purge_steps=4,
            )
            self.assertEqual(len(train_out["models"]), 2)
            self.assertTrue((root / "models/training_summary.json").is_file())

            comp_dir = root / "comp"
            for b, w in (("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")):
                d = comp_dir / "smart_buildings/training_scenarios" / b / w
                d.mkdir(parents=True, exist_ok=True)
                (d / "config.gin").write_text("# dummy", encoding="utf-8")

            obs = make_thermal_observations(meta, steps=6, seed=33)
            calls: list[tuple[str, str]] = []
            score_map = {
                "v22_teacher_m005_g6": 0.00745,
                "v22_vacancy_teacher": 0.00760,
                "v6op_v1_s100": 0.00730,
                "v6op_v2lin_s100": 0.00720,
            }

            def fake_eval(ep_dir, scenario_dir, label, p_cls, steps):
                inst = p_cls(meta, None)
                inst.get_action(obs[0])
                calls.append((label, scenario_dir.name))
                sc = score_map[label]
                return {
                    "total_steps": steps,
                    "total_reward": -sc * steps,
                    "total_normalized_productivity_regret": -0.0005 * steps,
                    "total_normalized_energy_cost": 0.004 * steps,
                    "total_normalized_carbon_emission": 0.003 * steps,
                }

            eval_specs = [
                # Put tuned no-model ablation BEFORE default teacher to verify teacher_reference picks default!
                {
                    "name": "v22_teacher_m005_g6",
                    "use_model": False,
                    "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
                },
                {
                    "name": "v22_vacancy_teacher",
                    "use_model": False,
                    "economic_overrides": {},
                },
                {
                    "name": "v6op_v1_s100",
                    "use_model": True,
                    "model_path": train_out["model_paths"]["v6op_v1_s100"],
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "economic_overrides": {},
                },
                {
                    "name": "v6op_v2lin_s100",
                    "use_model": True,
                    "model_path": train_out["model_paths"]["v6op_v2lin_s100"],
                    "residual_scale": 1.0,
                    "max_delta_k": 0.75,
                    "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
                },
            ]

            eval_out = root / "eval"
            rep = run_v6_vacancy_evaluation(
                comp_dir=comp_dir,
                model_path=None,
                output_dir=eval_out,
                specs=eval_specs,
                scenarios=[("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")],
                steps=288,
                evaluator=fake_eval,
            )
            self.assertEqual(len(calls), 8)
            self.assertEqual(rep["teacher_reference"], "v22_vacancy_teacher")
            self.assertEqual(rep["summaries"][0]["policy"], "v6op_v2lin_s100")
            self.assertEqual(rep["summaries"][0]["wins_vs_teacher"], 2)
            self.assertTrue((eval_out / "evaluation_summary.csv").is_file())
            self.assertTrue((eval_out / "evaluation_results.csv").is_file())

            # Atomic receipt resume: 0 new calls
            calls.clear()
            run_v6_vacancy_evaluation(
                comp_dir=comp_dir,
                model_path=None,
                output_dir=eval_out,
                specs=eval_specs,
                scenarios=[("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")],
                steps=288,
                resume=True,
                evaluator=fake_eval,
            )
            self.assertEqual(len(calls), 0)

    def test_generated_v6_notebooks_match_disk_and_compile_cleanly(self) -> None:
        disk_paths = [
            (
                build_thermal_v6_notebooks.EVAL_ZEROSHOT_PATH,
                build_thermal_v6_notebooks.build_eval_zeroshot_notebook(),
            ),
            (
                build_thermal_v6_notebooks.SUBMISSION_V6_PATH,
                build_thermal_v6_notebooks.build_submission_v6_notebook(),
            ),
            (
                build_thermal_v6_notebooks.COLLECT_ONPOLICY_PATH,
                build_thermal_v6_notebooks.build_collect_onpolicy_notebook(),
            ),
            (
                build_thermal_v6_notebooks.TRAIN_EVAL_ONPOLICY_PATH,
                build_thermal_v6_notebooks.build_train_eval_onpolicy_notebook(),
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
