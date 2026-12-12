import unittest
import numpy as np

from smart_buildings.learning.two_step_thermal_policy import TwoStepThermalPolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta


class TwoStepTests(unittest.TestCase):
    def test_pulse_buys_a_comfortable_unpowered_step_with_less_average_heat(self):
        p = TwoStepThermalPolicy(_make_meta(), None, two_step_min_gain=0.)
        reference = VacancyAwareThermalPolicy(_make_meta(), None)
        p.theta[:, 0] = reference.theta[:, 0] = .9
        now = np.full(2, 294.15)
        free = np.full(2, 294.)
        lower, upper = np.full(2, 294.1), np.full(2, 296.9)
        args = (p.ahu_controllers[0], p.groups[0], now, free, lower, upper, 350., 280.)
        base, pulse = reference._allocate(*args), p._allocate(*args)
        self.assertIsNotNone(pulse)
        self.assertEqual(p.two_step_selected, 1)
        # Independently advance the same identified plant with the delivered
        # first-step heat and then zero heat. Both steps must stay comfortable.
        first = pulse[5]
        heat_effect = first - free
        second = first + .9 * (first - now) - heat_effect
        self.assertTrue(np.all(first >= lower - .02))
        self.assertTrue(np.all(second >= lower - .02))
        self.assertTrue(np.all(first <= upper))
        self.assertLess(p._power(pulse, now, 350., 280.)[1] / 2,
                        p._power(base, now, 350., 280.)[1])

    def test_does_not_change_warm_weather_allocation(self):
        p = TwoStepThermalPolicy(_make_meta(), None)
        reference = VacancyAwareThermalPolicy(_make_meta(), None)
        args = (p.ahu_controllers[0], p.groups[0], np.full(2, 298.),
                np.full(2, 298.1), np.full(2, 294.1), np.full(2, 296.9), 310., 310.)
        expected, actual = reference._allocate(*args), p._allocate(*args)
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(p.two_step_attempts, 0)


if __name__ == '__main__':
    unittest.main()
