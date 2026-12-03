"""Unit tests for AdaptivePlantPolicy and AdaptivePlantConfig."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig, AdaptivePlantPolicy


def _make_meta():
    obs_names = [
        "VAV_1_zone_air_temperature_sensor",
        "VAV_1_zone_air_heating_temperature_setpoint_sensor",
        "VAV_1_zone_air_cooling_temperature_setpoint_sensor",
        "VAV_2_zone_air_temperature_sensor",
        "VAV_2_zone_air_heating_temperature_setpoint_sensor",
        "VAV_2_zone_air_cooling_temperature_setpoint_sensor",
        "ahs_ahu_1_outside_air_temperature_sensor",
        "ahs_ahu_1_supply_air_temperature_sensor",
        "comfort_mode_now",
        "comfort_mode_soon",
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
    ]
    return {
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 298.0),
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "n_discrete_action": 2,
        "n_continuous_action": 9,
        "temp_indices": [0],
        "pressure_indices": [1, 4],
        "recirculation_indices": [2],
        "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 6},
            "VAV_2": {"supply_air_damper_percentage_command": 7, "reheat_valve_percentage_command": 8},
        },
        "observation_field_names": obs_names,
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 2.0},
        },
    }


def _make_obs(t1_k=295.0, t2_k=295.0, oat_k=273.15, comfort_now=1.0, comfort_soon=1.0, lo=294.0, hi=297.0):
    return np.array([
        (t1_k - 295.0) / 2.0, lo, hi,
        (t2_k - 295.0) / 2.0, lo, hi,
        oat_k, 290.0,
        comfort_now, comfort_soon,
        0.0, -1.0, 1.0, 0.0,
    ], dtype=np.float32)


class AdaptivePlantPolicyTests(unittest.TestCase):
    def test_config_vector_and_json_roundtrip(self):
        cfg = AdaptivePlantConfig(preheat_blend=0.85, kp_cool=0.25)
        vec = cfg.to_vector()
        restored = AdaptivePlantConfig.from_vector(vec)
        self.assertTrue(np.allclose(restored.to_vector(), vec))

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            loaded = AdaptivePlantConfig.from_json(path)
            self.assertEqual(loaded, cfg)

    def test_cold_ambient_keeps_heating_fan_pressure_low(self):
        policy = AdaptivePlantPolicy(_make_meta(), None)
        obs = _make_obs(t1_k=290.0, t2_k=290.5, oat_k=253.15, comfort_now=1.0, comfort_soon=1.0)
        action = policy.get_action(obs)
        cont, disc = action["continuous_action"], action["discrete_action"]
        self.assertEqual(cont.shape, (9,))
        self.assertEqual(disc.shape, (2,))
        self.assertTrue(np.all(np.isfinite(cont)))
        self.assertTrue(np.all(np.abs(cont) <= 1.0))
        self.assertTrue(np.isin(disc, [0, 1]).all())
        self.assertEqual(disc[0], 1)
        self.assertEqual(disc[1], 1)
        self.assertEqual(cont[2], 1.0)
        self.assertLess(cont[1], -0.5)

    def test_preheat_activates_before_work_via_comfort_soon(self):
        policy = AdaptivePlantPolicy(_make_meta(), None)
        obs_night = _make_obs(t1_k=290.0, t2_k=290.0, oat_k=260.0, comfort_now=0.0, comfort_soon=0.0, lo=289.0, hi=298.0)
        act_night = policy.get_action(obs_night)
        self.assertEqual(act_night["discrete_action"][0], 0)

        policy.reset()
        obs_soon = _make_obs(t1_k=290.0, t2_k=290.0, oat_k=260.0, comfort_now=0.0, comfort_soon=1.0, lo=289.0, hi=298.0)
        act_soon = policy.get_action(obs_soon)
        self.assertEqual(act_soon["discrete_action"][0], 1)
        self.assertEqual(act_soon["discrete_action"][1], 1)

    def test_slew_rate_damping_limits_step_swing(self):
        policy = AdaptivePlantPolicy(_make_meta(), None, AdaptivePlantConfig(max_du_per_step=0.20, u_ema_alpha=0.5))
        act1 = policy.get_action(_make_obs(t1_k=303.0, t2_k=303.0, oat_k=310.0))
        u1 = float(act1["continuous_action"][0])
        act2 = policy.get_action(_make_obs(t1_k=288.0, t2_k=288.0, oat_k=310.0))
        u2 = float(act2["continuous_action"][0])
        self.assertLessEqual(abs(u2 - u1), 0.20 + 1e-6)
        self.assertEqual(act1["discrete_action"][1], 0)


if __name__ == "__main__":
    unittest.main()
