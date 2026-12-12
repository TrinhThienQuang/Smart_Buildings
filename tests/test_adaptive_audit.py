"""Verify frozen-source provenance, mechanism removal, split exclusion and receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from smart_buildings.learning import adaptive_audit as audit
from smart_buildings.learning.direct_reward_optimizer import DEFAULT_TRAIN_PANEL
from test_adaptive_plant_policy import _make_meta, _make_obs

ROOT = Path(__file__).resolve().parents[1]


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = (ROOT / "smart_buildings/learning/adaptive_plant_policy.py").read_text()
        self.module = audit.load_module(self.source, "audit_test_policy")
        self.config = self.module.AdaptivePlantConfig()
        self.artifact = {"module": self.module, "source": self.source, "config": self.config,
                         "source_sha256": hashlib.sha256(self.source.encode()).hexdigest(),
                         "config_bytes": json.dumps(self.config.to_dict()).encode(),
                         "config_sha256": "test-config", "optimization_panel": DEFAULT_TRAIN_PANEL,
                         "prior_validation_mean": .019837}

    def tearDown(self):
        self.temp.cleanup()

    def test_twelve_pairs_are_disjoint_from_optimizer_and_not_new_buildings(self):
        pairs, keys, steps = audit.plan(self.artifact, "generalization")
        self.assertEqual(len(pairs), 12)
        self.assertFalse(set(pairs) & set(DEFAULT_TRAIN_PANEL))
        self.assertEqual(set(pairs) | set(DEFAULT_TRAIN_PANEL), set(audit.TRAIN_PAIRS))
        self.assertEqual(keys, ("frozen_optimized", "adaptive_default"))
        self.assertEqual(steps, 8640)

    def test_champion_parity_and_each_variant_is_precise(self):
        _, keys, _ = audit.plan(self.artifact, "ablation")
        classes = audit.build_policies(self.artifact, keys)
        direct = self.module.AdaptivePlantPolicy(_make_meta(), None, self.config)
        champion = classes["frozen_optimized"](_make_meta(), None)
        for obs in (_make_obs(t1_k=303., t2_k=303.), _make_obs(t1_k=288., t2_k=289.)):
            original, wrapped = direct.get_action(obs), champion.get_action(obs)
            for key in original:
                np.testing.assert_array_equal(original[key], wrapped[key])
        night = _make_obs(t1_k=290., t2_k=290., comfort_now=0., comfort_soon=1., lo=289., hi=298.)
        lookahead = classes["frozen_optimized"](_make_meta(), None).get_action(night)
        disabled = classes["no_lookahead"](_make_meta(), None).get_action(night)
        self.assertEqual(lookahead["discrete_action"][0], 1)
        self.assertEqual(disabled["discrete_action"][0], 0)
        damped = classes["no_damping"](_make_meta(), None)
        self.assertEqual(damped.cfg.max_du_per_step, 2.)
        cold = _make_obs(t1_k=290., t2_k=290., oat_k=253.)
        original = classes["frozen_optimized"](_make_meta(), None)
        coupled = classes["coupled_heat_pressure"](_make_meta(), None)
        for _ in range(10):
            a, b = original.get_action(cold), coupled.get_action(cold)
        self.assertLess(a["continuous_action"][1], b["continuous_action"][1])

    def make_archived_fixture(self):
        root = self.root / "input11"
        opt, val = root / "adaptive-opt-full", root / "adaptive-val-full"
        opt.mkdir(parents=True)
        val.mkdir()
        source_root = root / "adaptive_plant_runtime/smart_buildings"
        hashes = {}
        for name in audit.ARCHIVED_FILES:
            path = source_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text((ROOT / "smart_buildings" / name).read_text())
            hashes["smart_buildings/" + name] = audit.sha256_file(path)
        cfg = opt / "best_config.json"
        cfg.write_bytes(self.artifact["config_bytes"])
        (opt / "optimization_report.json").write_text(json.dumps({"chosen_config": self.config.to_dict(), "train_panel": DEFAULT_TRAIN_PANEL}))
        digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        digest = hashlib.sha256((digest + "reference").encode()).hexdigest()
        (val / "manifest.json").write_text(json.dumps({"policy_source_sha256": digest, "model_sha256": audit.sha256_file(cfg)}))
        (val / "ablation_report.json").write_text(json.dumps({"status": "complete_holdout_10", "mean_score": {"adaptive_optimized": .019837},
            "comparisons": {"adaptive_optimized": {"passes_development_gate": True}}}))
        return root, cfg

    def test_archive_requires_exact_validated_config_and_source(self):
        root, cfg = self.make_archived_fixture()
        artifact = audit.load_artifact(root, "reference")
        self.assertEqual(artifact["config"].to_dict(), self.config.to_dict())
        cfg.write_text(json.dumps(self.module.AdaptivePlantConfig(kp_heat=.4).to_dict()))
        with self.assertRaisesRegex(ValueError, "not the config"):
            audit.load_artifact(root, "reference")
        cfg.write_bytes(self.artifact["config_bytes"])
        policy_path = root / "adaptive_plant_runtime/smart_buildings/learning/adaptive_plant_policy.py"
        policy_path.write_text(self.source + "\n# changed\n")
        with self.assertRaisesRegex(ValueError, "source"):
            audit.load_artifact(root, "reference")

    def test_resume_and_changed_manifest_rejection(self):
        pairs, _, _ = audit.plan(self.artifact, "smoke")
        for b, w in pairs:
            directory = self.root / "smart_buildings/training_scenarios" / b / w
            directory.mkdir(parents=True)
            (directory / "config.gin").write_text("fixture")
        calls = []
        def evaluator(result, scenario, key, cls, steps):
            calls.append(key)
            policy = cls(_make_meta(), None)
            for _ in range(steps):
                policy.get_action(_make_obs())
            summary = {"total_steps": steps, "total_reward": -.02 * steps}
            (result / key).mkdir(parents=True)
            audit.write_json(result / key / "summary.json", summary)
            return summary
        output = self.root / "results"
        first = audit.run(self.root, self.artifact, output, "smoke", evaluator, test_steps=2)
        self.assertEqual(first["status"], "smoke_only")
        self.assertEqual(len(calls), 8)
        audit.run(self.root, self.artifact, output, "smoke", evaluator, test_steps=2)
        self.assertEqual(len(calls), 8)
        self.artifact["config_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Manifest changed"):
            audit.run(self.root, self.artifact, output, "smoke", evaluator, test_steps=2)


if __name__ == "__main__":
    unittest.main()
