"""Unit tests for Adaptive Teacher rollout loading and Adaptive Plant + Ridge Zone."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import build_adaptive_ridge_notebooks
from smart_buildings.learning.adaptive_ridge import (
    build_adaptive_ridge_policy_class,
    load_adaptive_teacher,
    run_adaptive_ridge_evaluation,
)
from smart_buildings.learning.rollout_dataset import find_collection, load_collection
from smart_buildings.learning.zone_baseline import (
    FEATURE_NAMES_V1,
    FEATURE_NAMES_V1_TANH,
    FEATURE_NAMES_V2,
    FEATURE_NAMES_V2_LINEAR,
    RidgeModel,
    ZoneFeatureEncoder,
)
from tests.test_ridge_v3 import make_two_ahu_metadata, make_varying_observations

DUMMY_ADAPTIVE_POLICY_SOURCE = '''
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class AdaptivePlantConfig:
    kp_heat: float = 0.35

class AdaptivePlantPolicy:
    def __init__(self, building_meta_data, action_spec=None, config=None):
        self.meta = building_meta_data
        self.config = config or AdaptivePlantConfig()
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def get_action(self, obs):
        cont = np.full(self.n_continuous, 0.25, dtype=np.float32)
        disc = np.ones(self.n_discrete, dtype=np.int32)
        return {"continuous_action": cont, "discrete_action": disc}
'''.lstrip()


def write_adaptive_rollout_fixture(
    root: Path, steps: int = 10, *, policy_key: str = "adaptive_teacher"
) -> tuple[Path, dict]:
    meta = make_two_ahu_metadata()
    obs = make_varying_observations(meta, steps=steps)
    root.mkdir(parents=True, exist_ok=True)
    teacher_dir = root / "teacher"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    (teacher_dir / "adaptive_plant_policy.py").write_text(
        DUMMY_ADAPTIVE_POLICY_SOURCE, encoding="utf-8"
    )
    (teacher_dir / "best_config.json").write_text(json.dumps({"kp_heat": 0.42}), encoding="utf-8")

    for weather in ("fairbanks_1", "phoenix_5"):
        folder = root / "building_train_1" / weather / policy_key
        folder.mkdir(parents=True, exist_ok=True)
        actions = np.zeros((steps, meta["n_continuous_action"]), dtype=np.float32)
        action_fields = [{"device": "plant", "setpoint": "unused"} for _ in range(actions.shape[1])]
        for dev, mapping in meta["zone_action_indices"].items():
            for field, idx in mapping.items():
                action_fields[idx] = {"device": dev, "setpoint": field}
                actions[:, idx] = np.linspace(-0.6, 0.6, steps)
        rewards = -np.linspace(0.01, 0.20, steps)
        np.savez(
            folder / "rollout.npz",
            observations=obs,
            continuous_actions=actions,
            discrete_actions=np.zeros((steps, meta["n_discrete_action"]), dtype=np.int32),
            rewards=rewards,
            step=np.arange(steps),
            terminated=np.zeros(steps, dtype=bool),
            truncated=np.zeros(steps, dtype=bool),
        )
        rollout_meta = {
            "schema_version": 1,
            "building": "building_train_1",
            "weather": weather,
            "policy_key": policy_key,
            "num_steps": steps,
            "requested_steps": steps,
            "building_metadata": meta,
            "action_fields": {"continuous_actions": action_fields},
            "source": {"evaluate_sha256": hashlib.sha256(b"eval").hexdigest()},
        }
        (folder / "rollout_metadata.json").write_text(json.dumps(rollout_meta), encoding="utf-8")
        (folder / "summary.json").write_text(
            json.dumps({"total_steps": steps, "total_reward": float(rewards.sum())}),
            encoding="utf-8",
        )
        (folder / "timeseries.csv").write_text(
            "reward,occupancy\n" + "".join(f"{r!r},5\n" for r in rewards.tolist()),
            encoding="utf-8",
            newline="\n",
        )
    return root, meta


class AdaptiveRidgeTests(unittest.TestCase):
    def test_rollout_loader_and_notebook_03_train_on_adaptive_teacher_and_copy_teacher(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "notebooks/ridge/01_ridge_zone/03_train_baseline.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rollout_dir, _ = write_adaptive_rollout_fixture(
                root / "input/exp-quang-adaptive-rollouts/adaptive-distill-rollouts-full",
                steps=10,
            )
            found = find_collection(root / "input", expected_policy="adaptive_teacher")
            self.assertEqual(found, rollout_dir.resolve())
            manifest, episodes = load_collection(
                found, expected_steps=10, expected_policy="adaptive_teacher"
            )
            self.assertEqual(manifest["policy_key"], "adaptive_teacher")
            self.assertEqual(len(episodes), 2)

            scope: dict = {}
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in nb["cells"]:
                    if cell["cell_type"] != "code":
                        continue
                    exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
                    if cell["id"] == "parameters":
                        scope.update(
                            INPUT_ROOT=root / "input",
                            WORK_ROOT=root / "output",
                            OUTPUT_DIR=root / "output/ridge-adaptive-v2",
                            EXPERIMENT_ID="ridge-adaptive-v2",
                            EXPECTED_POLICY_KEY="adaptive_teacher",
                            FEATURE_VERSION="zone-v2",
                            REWARD_WEIGHT_MODE="none",
                            EXPECTED_EPISODE_STEPS=10,
                            PURGE_STEPS=2,
                        )
            out = root / "output/ridge-adaptive-v2"
            self.assertTrue((out / "zone_ridge.npz").is_file())
            self.assertTrue((out / "teacher/best_config.json").is_file())
            self.assertTrue((out / "teacher/adaptive_plant_policy.py").is_file())
            report = json.loads((out / "training_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["teacher_policy_key"], "adaptive_teacher")
            self.assertEqual(RidgeModel.load(out / "zone_ridge.npz").feature_version, "zone-v2")

    def test_adaptive_ridge_policy_overrides_only_zone_actions_and_evaluates_with_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rollout_dir, meta = write_adaptive_rollout_fixture(root / "rollouts", steps=10)
            teacher = load_adaptive_teacher(
                rollout_dir, expected_config_sha256=None, expected_policy_sha256=None
            )
            obs = make_varying_observations(meta, steps=6)
            enc = ZoneFeatureEncoder(meta, feature_version="zone-v2")
            x = enc.transform(obs).reshape(-1, len(FEATURE_NAMES_V2))
            y = np.tile([-0.4, 0.7], (len(x), 1))
            model_path = root / "zone_ridge.npz"
            RidgeModel.fit(x, y, alpha=1.0, feature_version="zone-v2").save(model_path)

            cls = build_adaptive_ridge_policy_class(
                teacher, model_path=model_path, policy_name="ridge_v2"
            )
            policy = cls(meta, action_spec=None)
            action = policy.get_action(obs[0])
            # Plant actions remain untouched (0.25); zone actions come from Ridge (~[-0.4, 0.7])
            self.assertAlmostEqual(float(action["continuous_action"][0]), 0.25, places=5)
            zone_vals = action["continuous_action"][policy.encoder.action_indices]
            np.testing.assert_allclose(zone_vals, np.tile([-0.4, 0.7], (3, 1)), atol=1e-4)
            self.assertEqual(policy.prediction_steps, 1)
            self.assertEqual(policy.fallback_steps, 0)
            policy.reset()
            self.assertEqual(policy.prediction_steps, 0)

            # Prepare fake competition directory and mock evaluator to verify receipts & CSVs
            comp_dir = root / "comp"
            for b, w in [("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")]:
                d = comp_dir / "smart_buildings/training_scenarios" / b / w
                d.mkdir(parents=True, exist_ok=True)
                (d / "config.gin").write_text("# dummy", encoding="utf-8")

            calls: list[tuple[str, str]] = []

            def fake_eval(ep_dir, scenario_dir, label, p_cls, steps):
                inst = p_cls(meta, None)
                inst.get_action(obs[0])
                calls.append((label, scenario_dir.name))
                return {
                    "total_steps": steps,
                    "total_reward": -0.02 * steps if label == "ridge_v2" else -0.025 * steps,
                    "total_normalized_productivity_regret": -0.01 * steps,
                    "total_normalized_energy_cost": 0.03 * steps,
                    "total_normalized_carbon_emission": 0.02 * steps,
                }

            out_dir = root / "eval_out"
            rep1 = run_adaptive_ridge_evaluation(
                comp_dir=comp_dir,
                teacher=teacher,
                candidates={"adaptive_teacher": None, "ridge_v2": model_path},
                output_dir=out_dir,
                scenarios=[("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")],
                steps=288,
                evaluator=fake_eval,
            )
            self.assertEqual(len(calls), 4)
            self.assertEqual(rep1["summaries"][0]["policy"], "ridge_v2")
            self.assertTrue((out_dir / "evaluation_summary.csv").is_file())
            self.assertTrue((out_dir / "evaluation_results.csv").is_file())

            # Second run with resume=True must reuse all 4 receipts (0 new evaluator calls)
            calls.clear()
            run_adaptive_ridge_evaluation(
                comp_dir=comp_dir,
                teacher=teacher,
                candidates={"adaptive_teacher": None, "ridge_v2": model_path},
                output_dir=out_dir,
                scenarios=[("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")],
                steps=288,
                resume=True,
                evaluator=fake_eval,
            )
            self.assertEqual(len(calls), 0)

    def test_generated_adaptive_ridge_notebooks_compile(self) -> None:
        for nb in (
            build_adaptive_ridge_notebooks.build_eval_notebook(),
            build_adaptive_ridge_notebooks.build_submission_notebook(),
        ):
            self.assertEqual(nb["nbformat"], 4)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), cell["id"], "exec")

    def test_zone_v2_linear_schema_matches_batch_and_online_without_quadratics(self) -> None:
        meta = make_two_ahu_metadata()
        obs = make_varying_observations(meta, steps=8)
        self.assertEqual(len(FEATURE_NAMES_V2_LINEAR), 23)
        self.assertNotIn("below_heating_sq", FEATURE_NAMES_V2_LINEAR)
        self.assertNotIn("above_cooling_sq", FEATURE_NAMES_V2_LINEAR)

        enc_batch = ZoneFeatureEncoder(meta, feature_version="zone-v2-linear")
        batch_feats = enc_batch.transform(obs)
        self.assertEqual(batch_feats.shape, (8, 3, 23))

        enc_step = ZoneFeatureEncoder(meta, feature_version="zone-v2-linear")
        enc_step.reset()
        step_feats = np.stack([enc_step.transform_step(row) for row in obs], axis=0)
        np.testing.assert_allclose(step_feats, batch_feats, atol=1e-12)

        x = batch_feats.reshape(-1, 23)
        y = np.tile([0.2, -0.3], (len(x), 1))
        model = RidgeModel.fit(x, y, alpha=10.0, feature_version="zone-v2-linear")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "zone_ridge.npz"
            model.save(p)
            with np.load(p, allow_pickle=False) as raw:
                self.assertNotIn("regime_mode", raw.files)
            reloaded = RidgeModel.load(p)
            self.assertEqual(reloaded.feature_version, "zone-v2-linear")
            self.assertEqual(reloaded.regime_mode, "none")
            np.testing.assert_array_equal(reloaded.predict(x), model.predict(x))

    def test_regime_conditioned_ridge_separates_heating_cooling_and_comfort_regimes(self) -> None:
        rng = np.random.default_rng(123)
        n = 200
        x = rng.normal(size=(n, len(FEATURE_NAMES_V1)))
        oat_idx = FEATURE_NAMES_V1.index("outdoor_temperature_c")
        comf_idx = FEATURE_NAMES_V1.index("comfort_now")

        # Heating vs Cooling opposite slopes on feature 0
        x[: n // 2, oat_idx] = rng.uniform(-15.0, 10.0, size=n // 2)
        x[n // 2 :, oat_idx] = rng.uniform(20.0, 40.0, size=n - n // 2)
        y_hc = np.zeros((n, 2), dtype=np.float64)
        y_hc[: n // 2, 0] = np.clip(0.3 * x[: n // 2, 0], -0.9, 0.9)
        y_hc[: n // 2, 1] = 0.6
        y_hc[n // 2 :, 0] = np.clip(-0.3 * x[n // 2 :, 0], -0.9, 0.9)
        y_hc[n // 2 :, 1] = -0.6

        single = RidgeModel.fit(x, y_hc, alpha=1.0, feature_version="zone-v1", regime_mode="none")
        hc = RidgeModel.fit(x, y_hc, alpha=1.0, feature_version="zone-v1", regime_mode="heating_cooling")
        single_mae = float(np.abs(single.predict(x) - y_hc).mean())
        hc_mae = float(np.abs(hc.predict(x) - y_hc).mean())
        self.assertLess(hc_mae, single_mae * 0.25)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hc.npz"
            hc.save(p)
            reloaded = RidgeModel.load(p)
            self.assertEqual(reloaded.regime_mode, "heating_cooling")
            self.assertGreaterEqual(reloaded.regime_threshold, 10.0)
            self.assertLessEqual(reloaded.regime_threshold, 20.0)
            self.assertEqual(hc.regime_counts, (n // 2, n - n // 2))
            np.testing.assert_array_equal(reloaded.predict(x), hc.predict(x))

        # Scale-invariance check: double-scaled simulator OAT (~2800..3100°C) still splits 50/50
        x_scaled_oat = x.copy()
        x_scaled_oat[: n // 2, oat_idx] = rng.uniform(2800.0, 2920.0, size=n // 2)
        x_scaled_oat[n // 2 :, oat_idx] = rng.uniform(2980.0, 3100.0, size=n - n // 2)
        hc_scaled = RidgeModel.fit(
            x_scaled_oat, y_hc, alpha=1.0, feature_version="zone-v1", regime_mode="heating_cooling"
        )
        self.assertEqual(hc_scaled.regime_counts, (n // 2, n - n // 2))
        self.assertLess(float(np.abs(hc_scaled.predict(x_scaled_oat) - y_hc).mean()), single_mae * 0.25)

        # Comfort mode separation + degenerate single-side fallback
        x[:, comf_idx] = np.where(np.arange(n) < n // 2, 0.0, 1.0)
        y_comf = np.where(x[:, comf_idx : comf_idx + 1] >= 0.5, [0.5, -0.5], [-0.5, 0.5])
        comf = RidgeModel.fit(x, y_comf, alpha=1.0, feature_version="zone-v1", regime_mode="comfort")
        self.assertLess(float(np.abs(comf.predict(x) - y_comf).mean()), 0.05)

        x_one_side = x.copy()
        x_one_side[:, comf_idx] = 1.0
        fallback_model = RidgeModel.fit(
            x_one_side, y_comf, alpha=1.0, feature_version="zone-v1", regime_mode="comfort"
        )
        self.assertEqual(fallback_model.regime_counts, (0, n))
        self.assertTrue(np.isfinite(fallback_model.predict(x)).all())

    def test_zone_v1_tanh_is_bounded_and_4way_comfort_hc_splits_four_regimes(self) -> None:
        meta = make_two_ahu_metadata()
        obs = make_varying_observations(meta, steps=6)
        self.assertEqual(len(FEATURE_NAMES_V1_TANH), 20)

        enc_batch = ZoneFeatureEncoder(meta, feature_version="zone-v1-tanh")
        batch_feats = enc_batch.transform(obs)
        self.assertEqual(batch_feats.shape, (6, 3, 20))
        self.assertTrue(np.all(batch_feats[:, :, 18:] >= 0.0))
        self.assertTrue(np.all(batch_feats[:, :, 18:] < 1.0))

        enc_step = ZoneFeatureEncoder(meta, feature_version="zone-v1-tanh")
        enc_step.reset()
        step_feats = np.stack([enc_step.transform_step(row) for row in obs], axis=0)
        np.testing.assert_allclose(step_feats, batch_feats, atol=1e-12)

        # 4-way comfort_hc separates all 4 (comfort x cold/warm) regimes accurately
        rng = np.random.default_rng(77)
        n = 400
        x = rng.normal(size=(n, len(FEATURE_NAMES_V1_TANH)))
        oat_idx = FEATURE_NAMES_V1_TANH.index("outdoor_temperature_c")
        comf_idx = FEATURE_NAMES_V1_TANH.index("comfort_now")
        targets = np.array([[-0.7, 0.7], [-0.2, -0.8], [0.8, 0.4], [0.4, -0.5]], dtype=np.float64)
        y = np.empty((n, 2), dtype=np.float64)
        for q in range(4):
            sl = slice(q * 100, (q + 1) * 100)
            is_comf = q // 2
            is_warm = q % 2
            x[sl, comf_idx] = float(is_comf)
            x[sl, oat_idx] = rng.uniform(2980.0, 3080.0, 100) if is_warm else rng.uniform(2750.0, 2880.0, 100)
            y[sl] = targets[q]

        four_way = RidgeModel.fit(
            x, y, alpha=1.0, feature_version="zone-v1-tanh", regime_mode="comfort_hc"
        )
        self.assertEqual(four_way.regime_counts, (100, 100, 100, 100))
        self.assertEqual(four_way.regime_coef.shape, (4, 20, 2))
        self.assertLess(float(np.abs(four_way.predict(x) - y).mean()), 0.02)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "four_way.npz"
            four_way.save(p)
            reloaded = RidgeModel.load(p)
            self.assertEqual(reloaded.feature_version, "zone-v1-tanh")
            self.assertEqual(reloaded.regime_mode, "comfort_hc")
            self.assertEqual(reloaded.regime_coef.shape, (4, 20, 2))
            np.testing.assert_array_equal(reloaded.predict(x), four_way.predict(x))

    def test_notebook_03_batch_runs_trains_all_v4_variants_and_evaluates_with_num_workers(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "notebooks/ridge/01_ridge_zone/03_train_baseline.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rollout_dir, meta = write_adaptive_rollout_fixture(
                root / "input/exp-quang-adaptive-rollouts/adaptive-distill-rollouts-full",
                steps=10,
            )
            batch_cfg = [
                {"experiment_id": "ridge-v41-comf-a1e5", "feature_version": "zone-v1", "alpha": 1e5, "regime_mode": "comfort"},
                {"experiment_id": "ridge-v41-hc-med", "feature_version": "zone-v1", "alpha": 1e5, "regime_mode": "heating_cooling"},
                {"experiment_id": "ridge-v41-4way", "feature_version": "zone-v1", "alpha": 5e4, "regime_mode": "comfort_hc"},
                {"experiment_id": "ridge-v41-4way-tanh", "feature_version": "zone-v1-tanh", "alpha": 5e4, "regime_mode": "comfort_hc"},
            ]
            scope: dict = {}
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in nb["cells"]:
                    if cell["cell_type"] != "code":
                        continue
                    exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
                    if cell["id"] == "parameters":
                        scope.update(
                            INPUT_ROOT=root / "input",
                            WORK_ROOT=root / "output",
                            EXPECTED_POLICY_KEY="adaptive_teacher",
                            EXPECTED_EPISODE_STEPS=10,
                            PURGE_STEPS=2,
                            BATCH_RUNS=batch_cfg,
                        )
            summary = json.loads((root / "output/batch_training_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary), 4)
            for item in batch_cfg:
                sub_dir = root / "output" / item["experiment_id"]
                self.assertTrue((sub_dir / "zone_ridge.npz").is_file())
                self.assertTrue((sub_dir / "teacher/best_config.json").is_file())
                mdl = RidgeModel.load(sub_dir / "zone_ridge.npz")
                self.assertEqual(mdl.feature_version, item["feature_version"])
                self.assertEqual(mdl.regime_mode, item["regime_mode"])
                self.assertAlmostEqual(mdl.alpha, float(item["alpha"]))

            # Verify evaluation handles v2-linear & regime models with num_workers=4
            teacher = load_adaptive_teacher(
                rollout_dir, expected_config_sha256=None, expected_policy_sha256=None
            )
            obs = make_varying_observations(meta, steps=4)
            comp_dir = root / "comp"
            for b, w in [("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")]:
                d = comp_dir / "smart_buildings/training_scenarios" / b / w
                d.mkdir(parents=True, exist_ok=True)
                (d / "config.gin").write_text("# dummy", encoding="utf-8")

            def fake_eval(ep_dir, scenario_dir, label, p_cls, steps):
                inst = p_cls(meta, None)
                inst.get_action(obs[0])
                inst.get_action(obs[1])
                return {
                    "total_steps": steps,
                    "total_reward": -0.018 * steps,
                    "total_normalized_productivity_regret": -0.01 * steps,
                    "total_normalized_energy_cost": 0.025 * steps,
                    "total_normalized_carbon_emission": 0.02 * steps,
                }

            rep = run_adaptive_ridge_evaluation(
                comp_dir=comp_dir,
                teacher=teacher,
                candidates={
                    "four_way": root / "output/ridge-v41-4way/zone_ridge.npz",
                    "four_way_tanh": root / "output/ridge-v41-4way-tanh/zone_ridge.npz",
                },
                output_dir=root / "eval_v4",
                scenarios=[("building_train_7", "fairbanks_7"), ("building_train_8", "phoenix_4")],
                steps=288,
                num_workers=4,
                evaluator=fake_eval,
            )
            self.assertEqual(rep["num_workers"], 4)
            by_policy = {s["policy"]: s for s in rep["summaries"]}
            self.assertEqual(by_policy["four_way"]["feature_version"], "zone-v1")
            self.assertEqual(by_policy["four_way"]["regime_mode"], "comfort_hc")
            self.assertEqual(by_policy["four_way_tanh"]["feature_version"], "zone-v1-tanh")
            self.assertEqual(by_policy["four_way_tanh"]["regime_mode"], "comfort_hc")


if __name__ == "__main__":
    unittest.main()
