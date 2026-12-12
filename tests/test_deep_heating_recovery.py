import unittest
import numpy as np

from smart_buildings.learning.deep_heating_recovery_policy import DeepHeatingRecoveryPolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs
from test_ramped_thermal import clock


class DeepHeatingTests(unittest.TestCase):
    def make(self, **kwargs):
        return DeepHeatingRecoveryPolicy(_make_meta(), None, cooling_setback_k=15.,
                                         comfort_margin=.1, **kwargs)

    def test_first_unknown_night_retains_original_floor(self):
        p = self.make()
        o = _make_obs(comfort_now=0, comfort_soon=0, lo=289., hi=298.)
        self.assertEqual(p._zone_sensor_band(o, p.zones[0], 289., 298.), (274., 313.))
        p.opening_phase = 6.
        self.assertEqual(p._zone_sensor_band(o, p.zones[0], 289., 298.), (259., 313.))

    def test_cold_room_recovers_progressively_then_clears_at_occupancy(self):
        p = self.make()
        p.opening_phase = 6.
        bounds = []
        for hour, soon, temp in [(3., 0, 270.), (4., 0, 278.), (5., 1, 286.)]:
            o = clock(hour, soon=soon, temp=temp)
            lo, hi, _, _ = p._effective_schedule_band(o)
            zlo, _ = p._zone_sensor_band(o, p.zones[0], lo, hi)
            bounds.append(zlo + .1)
        self.assertAlmostEqual(bounds[0], 270., places=4)
        self.assertTrue(bounds[0] < bounds[1] < bounds[2] < 294.1)
        p._effective_schedule_band(clock(6., comfort=1, soon=1, temp=294.1))
        self.assertFalse(p.heating_trajectories)
        p.reset()
        self.assertIsNone(p.opening_phase)

    def test_disabled_recovery_with_original_setback_is_action_exact(self):
        p = self.make(setback_k=15., heating_recovery=False)
        old = VacancyAwareThermalPolicy(_make_meta(), None, setback_k=15.,
                                        cooling_setback_k=15., comfort_margin=.1)
        for i in range(20):
            o = _make_obs(t1_k=290. + i * .2, t2_k=295., oat_k=265.)
            a, b = old.get_action(o), p.get_action(o)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])


if __name__ == '__main__':
    unittest.main()
