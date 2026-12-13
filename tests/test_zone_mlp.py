"""Tests for zone_mlp feature encoding, causal zero-leakage, pure-NumPy MLP, and notebooks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from smart_buildings.learning.zone_mlp import (
    FEATURE_SETS,
    LearnedZoneMLPPolicy,
    MLPNumpyModel,
    ZoneMLPFeatureEncoder,
    _get_upgraded_teacher_class,
    apply_heating_only_pump_fix,
)

ROOT = Path(__file__).resolve().parents[1]
ZONE_MEAN = 294.15
ZONE_STD = 2.5


def make_building_meta(ahu_zones: dict[str, list[str]]) -> dict:
    num_ahus = len(ahu_zones)
    all_rooms = [room for rooms in ahu_zones.values() for room in rooms]
    num_zones = len(all_rooms)

    temp_indices = [3 * i for i in range(num_ahus)]
    pressure_indices = [3 * i + 1 for i in range(num_ahus)] + [3 * num_ahus + 1]
    recirculation_indices = [3 * i + 2 for i in range(num_ahus)]
    water_indices = [3 * num_ahus]

    zone_action_indices = {}
    zone_base = 3 * num_ahus + 2
    for idx, room in enumerate(all_rooms):
        vav = room.replace("room_", "VAV_")
        zone_action_indices[vav] = {
            "supply_air_damper_percentage_command": zone_base + 2 * idx,
            "reheat_valve_percentage_command": zone_base + 2 * idx + 1,
        }

    obs_fields = []
    for room in all_rooms:
        vav = room.replace("room_", "VAV_")
        obs_fields.extend(
            [
                f"{vav}_zone_air_temperature_sensor",
                f"{vav}_zone_air_heating_temperature_setpoint_sensor",
                f"{vav}_zone_air_cooling_temperature_setpoint_sensor",
                f"{vav}_supply_air_damper_percentage_command",
                f"{vav}_reheat_valve_percentage_command",
                f"{vav}_supply_air_flowrate_setpoint",
            ]
        )
    for ahu_id in ahu_zones:
        obs_fields.extend(
            [
                f"ahs_{ahu_id}_outside_air_temperature_sensor",
                f"ahs_{ahu_id}_supply_air_temperature_sensor",
                f"ahs_{ahu_id}_supervisor_run_command",
            ]
        )
    obs_fields.extend(
        [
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
        "n_discrete_action": num_ahus + 1,
        "n_continuous_action": 3 * num_ahus + 2 + 2 * num_zones,
        "temp_indices": temp_indices,
        "pressure_indices": pressure_indices,
        "recirculation_indices": recirculation_indices,
        "water_indices": water_indices,
        "zone_action_indices": zone_action_indices,
        "ahu_zone_assignments": ahu_zones,
        "observation_field_names": obs_fields,
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": ZONE_MEAN, "sample_std": ZONE_STD},
            "zone_air_heating_temperature_setpoint_sensor": {"sample_mean": 293.15, "sample_std": 2.0},
            "zone_air_cooling_temperature_setpoint_sensor": {"sample_mean": 297.15, "sample_std": 2.0},
            "outside_air_temperature_sensor": {"sample_mean": 288.15, "sample_std": 8.0},
            "supply_air_temperature_sensor": {"sample_mean": 290.15, "sample_std": 5.0},
        },
        "comfort_temp_window": [294.15, 297.15],
        "eco_temp_window": [289.15, 301.15],
        "morning_start_hour": 7,
        "evening_start_hour": 19,
    }


def make_obs_sequence(meta: dict, steps: int = 12) -> np.ndarray:
    fields = meta["observation_field_names"]
    seq = np.zeros((steps, len(fields)), dtype=np.float32)
    for t in range(steps):
        for i, name in enumerate(fields):
            if name.endswith("zone_air_temperature_sensor"):
                seq[t, i] = 0.1 * t + 0.01 * (i % 5)
            elif name.endswith("heating_temperature_setpoint_sensor"):
                seq[t, i] = -0.5
            elif name.endswith("cooling_temperature_setpoint_sensor"):
                seq[t, i] = 0.5
            elif name.endswith("outside_air_temperature_sensor"):
                seq[t, i] = 0.05 * t
            elif name.endswith("supply_air_temperature_sensor"):
                seq[t, i] = -0.2
        angle = 2.0 * math.pi * ((8 + t / 12.0) / 24.0)
        seq[t, fields.index("hod_sin_000")] = math.sin(angle)
        seq[t, fields.index("hod_cos_000")] = math.cos(angle)
        seq[t, fields.index("dow_sin_000")] = math.sin(0.5)
        seq[t, fields.index("dow_cos_000")] = math.cos(0.5)
    return seq


def make_random_mlp(feature_version: str = "zone-v2", hidden: int = 16, blocks: int = 2) -> MLPNumpyModel:
    rng = np.random.default_rng(7)
    d_in = len(FEATURE_SETS[feature_version])
    return MLPNumpyModel(
        feature_version=feature_version,
        x_mean=rng.normal(0.0, 1.0, size=(d_in,)).astype(np.float32),
        x_scale=rng.uniform(0.5, 2.0, size=(d_in,)).astype(np.float32),
        w_in=rng.normal(0.0, 0.2, size=(d_in, hidden)).astype(np.float32),
        b_in=rng.normal(0.0, 0.1, size=(hidden,)).astype(np.float32),
        block_ln_w=[np.ones((hidden,), dtype=np.float32) for _ in range(blocks)],
        block_ln_b=[np.zeros((hidden,), dtype=np.float32) for _ in range(blocks)],
        block_w1=[rng.normal(0.0, 0.2, size=(hidden, hidden)).astype(np.float32) for _ in range(blocks)],
        block_b1=[np.zeros((hidden,), dtype=np.float32) for _ in range(blocks)],
        block_w2=[rng.normal(0.0, 0.2, size=(hidden, hidden)).astype(np.float32) for _ in range(blocks)],
        block_b2=[np.zeros((hidden,), dtype=np.float32) for _ in range(blocks)],
        w_out=rng.normal(0.0, 0.2, size=(hidden, 2)).astype(np.float32),
        b_out=np.zeros((2,), dtype=np.float32),
    )


class ZoneMLPTests(unittest.TestCase):
    def setUp(self) -> None:
        self.meta_small = make_building_meta({"ahu_1": ["room_1", "room_2"], "ahu_2": ["room_3"]})
        self.meta_large = make_building_meta(
            {"ahu_1": [f"room_{i}" for i in range(1, 6)], "ahu_2": [f"room_{i}" for i in range(6, 12)]}
        )

    def test_causal_v2_batch_matches_stepwise_and_has_no_future_leakage(self) -> None:
        seq = make_obs_sequence(self.meta_small, steps=12)
        enc_batch = ZoneMLPFeatureEncoder(self.meta_small, feature_version="zone-v2")
        enc_step = ZoneMLPFeatureEncoder(self.meta_small, feature_version="zone-v2")

        batch_feats = enc_batch.transform(seq)
        self.assertEqual(batch_feats.shape, (12, 3, len(FEATURE_SETS["zone-v2"])))

        step_feats = np.stack([enc_step.transform_step(seq[t]) for t in range(len(seq))], axis=0)
        np.testing.assert_allclose(batch_feats, step_feats, rtol=1e-6, atol=1e-6)

        # Mutate future steps t>=6 and confirm features at t<6 are untouched
        seq_mut = seq.copy()
        seq_mut[6:] += 5.0
        mut_feats = enc_batch.transform(seq_mut)
        np.testing.assert_array_equal(batch_feats[:6], mut_feats[:6])

    def test_mlp_numpy_save_load_roundtrip_and_clipping(self) -> None:
        model = make_random_mlp("zone-v2", hidden=16, blocks=2)
        x = np.random.default_rng(1).normal(size=(10, len(FEATURE_SETS["zone-v2"]))).astype(np.float32)
        pred_before = model.predict(x)
        self.assertEqual(pred_before.shape, (10, 2))
        self.assertTrue(np.all(pred_before >= -1.0) and np.all(pred_before <= 1.0))

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "zone_mlp.npz"
            model.save(path)
            loaded = MLPNumpyModel.load(path)
            pred_after = loaded.predict(x)
            np.testing.assert_allclose(pred_before, pred_after, rtol=1e-6, atol=1e-6)

    def test_learned_policy_generalizes_and_falls_back_cleanly(self) -> None:
        for version in ("zone-v1", "zone-v2"):
            model = make_random_mlp(version, hidden=16, blocks=2)
            with TemporaryDirectory() as tmp:
                model_path = Path(tmp) / "zone_mlp.npz"
                model.save(model_path)

                for meta in (self.meta_small, self.meta_large):
                    obs_seq = make_obs_sequence(meta, steps=3)
                    policy = LearnedZoneMLPPolicy(meta, action_spec=None, model_path=model_path)
                    out = policy.get_action(obs_seq[0])
                    self.assertEqual(out["continuous_action"].dtype, np.float32)
                    self.assertEqual(out["discrete_action"].dtype, np.int32)
                    self.assertEqual(out["continuous_action"].shape, (meta["n_continuous_action"],))
                    self.assertEqual(out["discrete_action"].shape, (meta["n_discrete_action"],))
                    self.assertEqual(policy.prediction_steps, 1)

                    # Nonfinite obs triggers clean fallback without crashing
                    bad_obs = obs_seq[1].copy()
                    bad_obs[0] = np.nan
                    fb = policy.get_action(bad_obs)
                    self.assertEqual(policy.fallback_steps, 1)
                    self.assertEqual(fb["continuous_action"].shape, (meta["n_continuous_action"],))

    def test_generated_notebooks_are_valid_json(self) -> None:
        for nb_name in ("05_train_mlp.ipynb", "06_submission_mlp.ipynb"):
            nb_path = ROOT / "notebooks" / "mlp" / nb_name
            self.assertTrue(nb_path.is_file(), f"Missing {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 3)

        # Verify embedded core cells execute cleanly without NameError (e.g. forward refs)
        train_nb = json.loads((ROOT / "notebooks" / "mlp" / "05_train_mlp.ipynb").read_text(encoding="utf-8"))
        ns_train: dict = {}
        exec("".join(train_nb["cells"][2]["source"]), ns_train)
        self.assertIn("apply_heating_only_pump_fix", ns_train)
        sub_nb = json.loads((ROOT / "notebooks" / "mlp" / "06_submission_mlp.ipynb").read_text(encoding="utf-8"))
        ns_sub: dict = {}
        exec("".join(sub_nb["cells"][1]["source"]), ns_sub)
        self.assertIn("apply_heating_only_pump_fix", ns_sub)

    def test_upgraded_teacher_and_heating_only_pump_fix(self) -> None:
        upgraded_cls = _get_upgraded_teacher_class()
        self.assertTrue(upgraded_cls.USE_SENSOR_BAND)
        self.assertTrue(upgraded_cls.USE_WORST_ZONE)

        # Cooling only: all reheat closed (-1.0) and water_temp == -1.0 -> pump turned OFF
        n_cont = self.meta_small["n_continuous_action"]
        n_disc = self.meta_small["n_discrete_action"]
        cooling_action = {
            "continuous_action": np.full(n_cont, -1.0, dtype=np.float32),
            "discrete_action": np.ones(n_disc, dtype=np.int32),
        }
        fixed_cool = apply_heating_only_pump_fix(self.meta_small, cooling_action)
        self.assertEqual(int(fixed_cool["discrete_action"][-1]), 0)
        self.assertAlmostEqual(float(fixed_cool["continuous_action"][self.meta_small["pressure_indices"][-1]]), -1.0)

        # One zone opens reheat valve (> -0.99) -> pump kept ON
        heating_action = {
            "continuous_action": np.full(n_cont, -1.0, dtype=np.float32),
            "discrete_action": np.zeros(n_disc, dtype=np.int32),
        }
        vav1_reheat = self.meta_small["zone_action_indices"]["VAV_1"]["reheat_valve_percentage_command"]
        heating_action["continuous_action"][vav1_reheat] = 0.2
        fixed_heat = apply_heating_only_pump_fix(self.meta_small, heating_action)
        self.assertEqual(int(fixed_heat["discrete_action"][-1]), 1)
        self.assertAlmostEqual(float(fixed_heat["continuous_action"][self.meta_small["pressure_indices"][-1]]), 1.0)


if __name__ == "__main__":
    unittest.main()
