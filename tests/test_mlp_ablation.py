"""Validation protocol checks: complete coverage, exact artifact and cache identity."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from smart_buildings.learning.mlp_ablation import (
    HOLDOUT_PAIRS, POLICY_KEYS, build_policy_classes, find_frozen_model,
    run_ablation, sha256_file, summarize_results,
)


def rows_for(pairs, steps=8640):
    return [dict(building=b, weather=w, policy=p, total_steps=steps,
                 total_reward=(-1 if i % 2 else 1) * steps * (i + 1),
                 score=float(i + 1), fallback_steps=0)
            for i, (b, w) in enumerate(pairs) for p in POLICY_KEYS]


class AblationTests(unittest.TestCase):
    def test_score_is_mean_of_absolute_episode_rewards_and_full_coverage_required(self):
        rows = rows_for(HOLDOUT_PAIRS)
        _, _, report = summarize_results(rows, HOLDOUT_PAIRS, 8640)
        self.assertEqual(report["status"], "complete_holdout_10")
        self.assertEqual(report["mean_score"]["mlp_upgraded"], 5.5)
        for invalid in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                summarize_results(invalid, HOLDOUT_PAIRS, 8640)
        rows[0]["total_steps"] = 288
        with self.assertRaises(ValueError):
            summarize_results(rows, HOLDOUT_PAIRS, 8640)

    def test_subset_and_fallback_cannot_be_reported_as_full_holdout(self):
        pairs = HOLDOUT_PAIRS[:1]
        rows = rows_for(pairs, 288)
        self.assertEqual(summarize_results(rows, pairs, 288)[2]["status"], "smoke_or_subset_only")
        rows[-1]["fallback_steps"] = 1
        with self.assertRaises(ValueError):
            summarize_results(rows, pairs, 288)

    def test_model_is_selected_by_hash_instead_of_first_filename(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, content in (("a", b"old"), ("b", b"v2")):
                (root / name).mkdir()
                (root / name / "zone_mlp.npz").write_bytes(content)
            expected = root / "b/zone_mlp.npz"
            self.assertEqual(find_frozen_model(root, sha256_file(expected)), expected)
            with self.assertRaises(ValueError):
                find_frozen_model(root, "bad-hash")

    def test_factorial_wrappers_bind_each_plant_mode_and_unique_name(self):
        class Baseline:
            def __init__(self, meta, spec):
                pass
        class Upgraded(Baseline):
            pass
        class Learned(Baseline):
            def __init__(self, meta, spec, model_path, use_upgraded_plant):
                self.upgraded = use_upgraded_plant
        classes = build_policy_classes(Path("frozen.npz"), Learned, Upgraded, Baseline)
        for key, cls in classes.items():
            instance = cls({}, None)
            self.assertEqual(instance.name, key)
            if key.startswith("mlp_"):
                self.assertEqual(instance.upgraded, key.endswith("upgraded"))
            else:
                self.assertIsInstance(instance, Upgraded if key.endswith("upgraded") else Baseline)

    def test_resume_rejects_changed_source_and_skips_only_verified_episodes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            b, w = HOLDOUT_PAIRS[0]
            scenario = root / "smart_buildings/training_scenarios" / b / w
            scenario.mkdir(parents=True)
            (scenario / "config.gin").write_text("seed = 5")
            model = root / "zone_mlp.npz"
            model.write_bytes(b"frozen")
            calls = []

            class FakePolicy:
                last_instance = None

            def fake_evaluator(result_dir, cfg, key, cls, steps):
                from types import SimpleNamespace
                calls.append(key)
                cls.last_instance = SimpleNamespace(action_calls=steps, fallback_steps=0,
                                                    prediction_steps=steps if key.startswith("mlp_") else 0)
                summary = dict(total_reward=-4.0, total_steps=steps)
                folder = result_dir / key
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "summary.json").write_text(json.dumps(summary))
                return summary

            classes = {p: type(p, (FakePolicy,), {}) for p in POLICY_KEYS}
            kwargs = dict(policy_source_sha256="policy-hash", pairs=[(b, w)], steps=2,
                          evaluator=fake_evaluator)
            with patch("builtins.print"):
                run_ablation(root, model, root / "out", classes, **kwargs)
                run_ablation(root, model, root / "out", classes, **kwargs)
                self.assertEqual(len(calls), 4)
                (scenario / "config.gin").write_text("seed = 6")
                with self.assertRaisesRegex(ValueError, "Manifest"):
                    run_ablation(root, model, root / "out", classes, **kwargs)

    def test_generated_notebook_cells_compile_and_inference_has_no_torch_import(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/mlp/07_validate_mlp_ablation.ipynb").read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")
        import ast
        tree = ast.parse("".join(notebook["cells"][2]["source"]))
        source = ast.literal_eval(tree.body[0].value)
        self.assertNotIn("import torch", source)
        compile(source, "zone_mlp_runtime.py", "exec")


if __name__ == "__main__":
    unittest.main()
