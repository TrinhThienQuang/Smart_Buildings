import unittest
import numpy as np
from smart_buildings.learning.comfort_storage_policy import ComfortStoragePolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs
from test_ramped_thermal import clock


class ComfortStorageTests(unittest.TestCase):
    def test_disabled_variant_matches_original_actions(self):
        options = dict(setback_k=15., cooling_setback_k=15., water_temperature=350., comfort_margin=.1)
        new = ComfortStoragePolicy(_make_meta(), None, comfort_storage=False, **options)
        old = VacancyAwareThermalPolicy(_make_meta(), None, **options)
        for i in range(40):
            obs = _make_obs(t1_k=294. + i * .1, t2_k=298., oat_k=303.)
            a, b = new.get_action(obs), old.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_precharge_band_preserves_zone_offset_and_stops_at_opening(self):
        policy = ComfortStoragePolicy(_make_meta(), None, setback_k=15., cooling_setback_k=15.)
        policy.opening_phase = 6.
        policy.outside_history.extend(np.linspace(303., 315., 288))
        obs = clock(2., temp=301.)
        lo, hi, _, _ = policy._effective_schedule_band(obs)
        self.assertTrue(policy.charging)
        lower, upper = policy._zone_sensor_band(obs, policy.zones[0], lo, hi)
        self.assertAlmostEqual(lower + .1, 294.1)
        self.assertAlmostEqual(upper - .1, 294.3)
        policy._effective_schedule_band(clock(6., comfort=1, soon=1))
        self.assertFalse(policy.charging)

    def test_early_charge_caps_pressure_and_respects_coldest_room(self):
        policy = ComfortStoragePolicy(_make_meta(), None)
        policy.charging = True
        policy.remaining_hours = 3.
        inds = policy.groups[0]
        for free in [np.array([301., 300.]), np.array([301., 294.2])]:
            result = policy._allocate(policy.ahu_controllers[0], inds, free, free,
                                      np.full(2, 294.1), np.full(2, 294.3), 310., 303.)
            if result is not None:
                self.assertEqual(result[1], 200.)
                self.assertTrue((result[5] >= 294.1 - 1e-6).all())
                np.testing.assert_array_equal(result[4], np.zeros(2))
        self.assertIsNotNone(policy._allocate(policy.ahu_controllers[0], inds, np.full(2, 301.),
                                             np.full(2, 301.), np.full(2, 294.1), np.full(2, 294.3), 310., 303.))


if __name__ == '__main__':
    unittest.main()
