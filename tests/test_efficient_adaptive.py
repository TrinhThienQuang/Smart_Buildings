"""Physical invariants, causal state and paired-result gates for efficiency work."""
from concurrent.futures import Future
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig, AdaptivePlantPolicy
from smart_buildings.learning.efficient_adaptive_policy import EfficiencyConfig, EfficientAdaptivePolicy
from smart_buildings.learning.efficiency_experiment import candidates, run, summarize
from test_adaptive_plant_policy import _make_meta, _make_obs


def metadata():
    meta = _make_meta()
    meta["action_normalization_metadata"] = {
        "ahu_1_supply_air_static_pressure_setpoint": {
            "min_native_value": 0., "max_native_value": 2000.,
            "min_normalized_value": -1., "max_normalized_value": 1.,
        }
    }
    return meta


class EfficientAdaptiveTests(unittest.TestCase):
    def test_pressure_reset_preserves_each_flow_at_ventilation_floor_and_saturation(self):
        policy = EfficientAdaptivePolicy(metadata(), None)
        rng = np.random.default_rng(83)
        # Include low commands where the physical 200 Pa and 10% floors apply.
        for pressure in (-1., -.9, -.8, -.3, 0., .8, 1.):
            for damper in ((-1., -1.), (-1., .3), (-.9, 1.), tuple(rng.uniform(-1, 1, 2))):
                c = np.zeros(9, dtype=np.float32)
                c[1] = pressure
                c[[5, 7]] = damper
                original = c.copy()
                action = {"continuous_action": c, "discrete_action": np.array([1, 1], dtype=np.int32)}
                policy._reset_pressure(action)
                old_pa, new_pa = [max(200., (float(a[1]) + 1) * 1000) for a in (original, c)]
                old_flow = np.maximum(.1, (original[[5, 7]].astype(float) + 1) / 2) * np.sqrt(old_pa)
                new_flow = np.maximum(.1, (c[[5, 7]].astype(float) + 1) / 2) * np.sqrt(new_pa)
                np.testing.assert_allclose(old_flow, new_flow, rtol=3e-7, atol=1e-7)
                self.assertLessEqual(new_pa, old_pa + 1e-5)
                np.testing.assert_array_equal(c[[0, 2, 3, 4, 6, 8]], original[[0, 2, 3, 4, 6, 8]])
                self.assertTrue((np.abs(c) <= 1).all())

    def test_no_modification_when_fan_is_off(self):
        policy = EfficientAdaptivePolicy(metadata(), None)
        c = np.linspace(-1, 1, 9, dtype=np.float32)
        old = c.copy()
        policy._reset_pressure({"continuous_action": c, "discrete_action": np.array([0, 1])})
        np.testing.assert_array_equal(c, old)

    def test_disabled_mechanisms_match_champion_for_a_sequence(self):
        cfg = AdaptivePlantConfig()
        base = AdaptivePlantPolicy(metadata(), None, cfg)
        candidate = EfficientAdaptivePolicy(metadata(), None, cfg, EfficiencyConfig(pressure_reset=False))
        for t1, t2 in ((298., 299.), (300., 294.), (291., 293.), (295., 295.)):
            obs = _make_obs(t1_k=t1, t2_k=t2)
            before = obs.copy()
            expected, actual = base.get_action(obs), candidate.get_action(obs)
            np.testing.assert_array_equal(expected["continuous_action"], actual["continuous_action"])
            np.testing.assert_array_equal(expected["discrete_action"], actual["discrete_action"])
            np.testing.assert_array_equal(obs, before)

    def test_prediction_is_causal_bounded_and_reset_reproducible(self):
        policy = EfficientAdaptivePolicy(metadata(), None, efficiency=EfficiencyConfig(lead_steps=2., trend_alpha=1.))
        first = _make_obs(t1_k=297., t2_k=298.)
        initial = policy.get_action(first)
        policy.get_action(_make_obs(t1_k=299., t2_k=300.))
        policy.reset()
        repeated = policy.get_action(first)
        np.testing.assert_array_equal(initial["continuous_action"], repeated["continuous_action"])
        np.testing.assert_array_equal(initial["discrete_action"], repeated["discrete_action"])
        self.assertTrue(np.isfinite(repeated["continuous_action"]).all())

    def test_rejects_bad_parameters_and_missing_pressure_normalization(self):
        for kwargs in ({"lead_steps": float("nan")}, {"trend_alpha": 0}, {"min_damper": 0}):
            with self.assertRaises(ValueError):
                EfficiencyConfig(**kwargs)
        with self.assertRaises(KeyError):
            EfficientAdaptivePolicy(_make_meta(), None)

    def test_gate_rejects_short_or_incomplete_panels_and_single_scenario_win(self):
        pairs = tuple(("building", str(i)) for i in range(5))
        def rows(steps):
            return [{"building": b, "weather": w, "policy": key, "steps": steps,
                     "score": .02 if key == "champion" else .017}
                    for b, w in pairs for key in ("champion", "candidate")]
        result = summarize(rows(8640), pairs, ("champion", "candidate"), 8640)
        self.assertTrue(result["comparisons"]["candidate"]["passes_gate"])
        result = summarize(rows(288), pairs, ("champion", "candidate"), 288)
        self.assertFalse(result["comparisons"]["candidate"]["passes_gate"])
        with self.assertRaises(ValueError):
            summarize(rows(8640)[:-1], pairs, ("champion", "candidate"), 8640)
        single = rows(8640)
        for row in single:
            if row["policy"] == "candidate":
                row["score"] = .001 if row["weather"] == "0" else .021
        result = summarize(single, pairs, ("champion", "candidate"), 8640)
        self.assertFalse(result["comparisons"]["candidate"]["passes_gate"])

    def test_resume_rejects_corrupt_receipts_and_changed_scenario(self):
        calls = []
        class FakePool:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def submit(self, function, job):
                calls.append(job)
                _, b, w, key, _, steps, seed = job
                future = Future()
                future.set_result({"building": b, "weather": w, "policy": key, "steps": steps,
                                   "seed": seed, "score": .02 if key == "champion" else .017})
                return future
        with TemporaryDirectory() as tmp, patch("smart_buildings.learning.efficiency_experiment.ProcessPoolExecutor", FakePool):
            root = Path(tmp) / "repo"
            scenario = root / "smart_buildings/training_scenarios/building_train_1/fairbanks_1"
            scenario.mkdir(parents=True)
            gin = scenario / "config.gin"
            gin.write_text("original scenario")
            output = Path(tmp) / "output"
            configs = {k: v for k, v in candidates(AdaptivePlantConfig()).items() if k in ("champion", "lead1")}
            panel = (("building_train_1", "fairbanks_1"),)
            run(root, output, panel, configs, steps=288, workers=1)
            self.assertEqual(len(calls), 2)
            run(root, output, panel, configs, steps=288, workers=1)
            self.assertEqual(len(calls), 2)
            receipt = output / "building_train_1__fairbanks_1__lead1.json"
            original = receipt.read_text()
            changed = json.loads(original)
            changed["result"]["score"] = .001
            receipt.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "cache"):
                run(root, output, panel, configs, steps=288, workers=1)
            receipt.write_text(original)
            gin.write_text("changed scenario")
            with self.assertRaisesRegex(ValueError, "changed"):
                run(root, output, panel, configs, steps=288, workers=1)


if __name__ == "__main__":
    unittest.main()
