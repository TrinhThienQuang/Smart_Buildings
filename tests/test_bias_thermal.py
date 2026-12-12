import unittest
import numpy as np
from smart_buildings.learning.bias_thermal_policy import BiasThermalPolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class BiasThermalTests(unittest.TestCase):
    def test_disabled_and_warmup_actions_match_v22(self):
        options = dict(setback_k=15., cooling_setback_k=15., water_temperature=350.)
        old = VacancyAwareThermalPolicy(_make_meta(), None, **options)
        warm = BiasThermalPolicy(_make_meta(), None, **options)
        off = BiasThermalPolicy(_make_meta(), None, bias_selection=False, **options)
        for step in range(310):
            obs = _make_obs(t1_k=292. + np.sin(step / 5.), t2_k=296. + .5 * np.cos(step / 7.))
            expected, actual, disabled = old.get_action(obs), warm.get_action(obs), off.get_action(obs)
            for key in expected:
                np.testing.assert_array_equal(expected[key], disabled[key])
                if step < 288:
                    np.testing.assert_array_equal(expected[key], actual[key])
                np.testing.assert_array_equal(actual[key], warm.history[-1][0][key])
        warm.reset()
        self.assertEqual(warm.bias_calls, 0)
        self.assertIsNone(warm.bias_value)


if __name__ == '__main__':
    unittest.main()
