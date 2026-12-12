import unittest
import numpy as np

from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.pulsed_cooling_policy import PulsedCoolingPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class PulsedCoolingTests(unittest.TestCase):
    def test_disabled_reproduces_parent_actions_across_schedule_changes(self):
        parent = AlignedBandPolicy(_make_meta(), None)
        pulse = PulsedCoolingPolicy(_make_meta(), None, cooling_pulse_k=0.)
        for i in range(70):
            obs = _make_obs(t1_k=294. + .06*i, t2_k=297. - .03*i,
                            comfort_now=int(10 <= i < 55), comfort_soon=int(5 <= i < 55))
            a, b = parent.get_action(obs), pulse.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_pulse_stays_in_comfort_and_allows_a_single_coast_interval(self):
        pulse = PulsedCoolingPolicy(_make_meta(), None)
        parent = AlignedBandPolicy(_make_meta(), None)
        pulse.pulse_occupied = True
        now = np.array([296.9, 295.5])
        free = np.array([297.05, 295.5])
        lower, upper = np.full(2, 294.1), np.full(2, 296.9)
        args = (pulse.ahu_controllers[0], pulse.groups[0], now, free, lower, upper, 350., 310.)
        baseline, result = parent._allocate(*args), pulse._allocate(*args)
        self.assertIsNotNone(result)
        self.assertLess(result[5][0], baseline[5][0] - .3)
        self.assertTrue((result[5] >= lower - 1e-8).all())
        self.assertTrue((result[5] <= upper + 1e-8).all())
        np.testing.assert_array_equal(upper, np.full(2, 296.9))
        self.assertEqual(pulse.pulse_zone_requests, 1)
        # A coast interval with no new cooling request sends the original action.
        coast_args = (*args[:3], result[5], *args[4:])
        coast, ref = pulse._allocate(*coast_args), parent._allocate(*coast_args)
        self.assertIsNone(coast)
        self.assertIsNone(ref)
        pulse.reset()
        self.assertEqual(pulse.pulse_zone_requests, 0)

    def test_vacant_and_outside_schedule_preserve_parent_allocation(self):
        pulse = PulsedCoolingPolicy(_make_meta(), None)
        parent = AlignedBandPolicy(_make_meta(), None)
        args = (pulse.ahu_controllers[0], pulse.groups[0], np.array([297., 295.]),
                np.array([297.1, 295.]), np.full(2, 294.1), np.full(2, 296.9), 350., 310.)
        for occupied, vacant in [(False, False), (True, True)]:
            pulse.pulse_occupied, pulse.observed_vacant = occupied, vacant
            a, b = pulse._allocate(*args), parent._allocate(*args)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)


if __name__ == '__main__':
    unittest.main()
