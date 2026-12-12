import unittest
import numpy as np
from smart_buildings.learning.night_storage_policy import NightStoragePolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs
from test_ramped_thermal import clock


class NightStorageTests(unittest.TestCase):
    def test_disabled_storage_preserves_v22_actions(self):
        options = dict(setback_k=15., cooling_setback_k=15., recovery_hours=3., water_temperature=350.)
        new = NightStoragePolicy(_make_meta(), None, night_storage=False, **options)
        old = VacancyAwareThermalPolicy(_make_meta(), None, **options)
        for i in range(40):
            obs = _make_obs(t1_k=291. + .1 * i, t2_k=295., oat_k=303.)
            a, b = new.get_action(obs), old.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_cool_early_then_recover_without_using_future_weather(self):
        policy = NightStoragePolicy(_make_meta(), None, setback_k=15., cooling_setback_k=15., comfort_margin=.1)
        policy.opening_phase = 6.
        policy.outside_history.extend(np.linspace(303., 315., 288))
        upper, lower = [], []
        for hour, temperature in [(0., 301.), (2., 296.), (4., 292.), (5., 293.)]:
            if hour == 4.:
                policy.outside_history.append(270.)
            obs = clock(hour, soon=int(hour >= 5.), temp=temperature)
            lo, hi, _, _ = policy._effective_schedule_band(obs)
            a, b = policy._zone_sensor_band(obs, policy.zones[0], lo, hi)
            lower.append(a + .1)
            upper.append(b - .1)
            self.assertTrue(policy.bank_active)
        self.assertAlmostEqual(upper[0], 301.)
        self.assertLess(upper[1], upper[0])
        self.assertAlmostEqual(lower[2], 292.)
        self.assertGreater(lower[3], lower[2])
        policy._effective_schedule_band(clock(6., comfort=1, soon=1))
        self.assertFalse(policy.bank_active)

    def test_outside_air_can_heat_without_reheat_valves(self):
        policy = NightStoragePolicy(_make_meta(), None)
        n = len(policy.groups[0])
        result = policy._allocate(policy.ahu_controllers[0], policy.groups[0],
                                  np.full(n, 289.), np.full(n, 288.9),
                                  np.full(n, 290.), np.full(n, 297.), 310., 303.)
        self.assertIsNotNone(result)
        self.assertEqual(result[2], 0.)
        np.testing.assert_array_equal(result[4], np.zeros(n))
        np.testing.assert_allclose(result[5], 290., atol=1e-8)


if __name__ == '__main__':
    unittest.main()
