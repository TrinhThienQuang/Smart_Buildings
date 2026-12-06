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
from smart_buildings.learning.zone_baseline import FEATURE_NAMES_V2, RidgeModel, ZoneFeatureEncoder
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


def write_adaptive_rollout_fixture(root: Path, steps: int = 10) -> tuple[Path, dict]:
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
        folder = root / "building_train_1" / weather / "adaptive_teacher"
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
            "policy_key": "adaptive_teacher",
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
        nb_path = Path(__file__).resolve().parents[1] / "notebooks/03_train_baseline.ipynb"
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


if __name__ == "__main__":
    unittest.main()
