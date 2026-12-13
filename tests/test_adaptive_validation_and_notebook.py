"""Tests for adaptive_validation, direct_reward_optimizer, and generated notebooks 11/12."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from smart_buildings.learning import adaptive_validation as av
from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig
from smart_buildings.learning.direct_reward_optimizer import optimize_direct_reward
from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS

REPO_ROOT = Path(__file__).resolve().parents[1]


class AdaptiveValidationAndNotebookTests(unittest.TestCase):
    def test_summarize_computes_gate_against_ridge_when_present(self):
        rows = []
        for b, w in HOLDOUT_PAIRS:
            rows.append({"building": b, "weather": w, "policy": "pid_water", "score": 0.06, "total_steps": 8640})
            rows.append({"building": b, "weather": w, "policy": "ridge_reference", "score": 0.05, "total_steps": 8640})
            rows.append({"building": b, "weather": w, "policy": "adaptive_default", "score": 0.048, "total_steps": 8640})
            rows.append({"building": b, "weather": w, "policy": "adaptive_optimized", "score": 0.042, "total_steps": 8640})
        _, _, report = av.summarize(rows, HOLDOUT_PAIRS, 8640)
        self.assertEqual(report["status"], "complete_holdout_10")
        self.assertEqual(report["reference_policy"], "ridge_reference")
        self.assertTrue(report["comparisons"]["adaptive_optimized"]["passes_development_gate"])
        self.assertFalse(report["comparisons"]["adaptive_default"]["passes_development_gate"])

    def test_optimizer_runs_with_mocked_evaluator(self):
        target = AdaptivePlantConfig().to_vector()
        with TemporaryDirectory() as tmp:
            def fake_eval(comp_dir, building, weather, cfg_dict, steps):
                vec = AdaptivePlantConfig(**cfg_dict).to_vector()
                dist = float(np.linalg.norm((vec - target) / (1.0 + np.abs(target))))
                return {"building": building, "weather": weather, "steps": steps, "score": 0.03 + 0.05 * dist, "total_reward": -10.0}

            with patch("smart_buildings.learning.direct_reward_optimizer.evaluate_config_on_scenario", side_effect=fake_eval):
                summary = optimize_direct_reward(
                    REPO_ROOT,
                    Path(tmp),
                    train_panel=(("building_train_1", "fairbanks_1"), ("building_train_2", "phoenix_6")),
                    fast_steps=16,
                    confirm_steps=32,
                    n_iterations=2,
                    pop_size=2,
                    workers=1,
                )
            self.assertTrue((Path(tmp) / "best_config.json").is_file())
            self.assertTrue((Path(tmp) / "optimization_report.json").is_file())
            self.assertIn("chosen_config", summary)

    def test_generated_notebooks_parse_and_compile(self):
        for name in ("11_optimize_and_validate_plant.ipynb", "12_submit_adaptive_policy.ipynb"):
            nb = json.loads((REPO_ROOT / "notebooks" / "thermal_control" / name).read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(nb["cells"]), 3)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    compile(src, f"{name}:{cell.get('metadata', {}).get('tags')}", "exec")


if __name__ == "__main__":
    unittest.main()
