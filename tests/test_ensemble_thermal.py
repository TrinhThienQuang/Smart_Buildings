import unittest
import numpy as np

from smart_buildings.learning.ensemble_thermal_policy import EnsembleThermalPolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class EnsembleThermalTests(unittest.TestCase):
    def test_first_day_and_disabled_selection_preserve_v22_actions(self):
        options = dict(setback_k=15., cooling_setback_k=15., comfort_margin=.1,
                       water_temperature=350., pump_reset=True)
        old = VacancyAwareThermalPolicy(_make_meta(), None, **options)
        new = EnsembleThermalPolicy(_make_meta(), None, **options)
        disabled = EnsembleThermalPolicy(_make_meta(), None, observer_selection=False, **options)
        for i in range(310):
            obs = _make_obs(t1_k=292. + np.sin(i / 5.),
                            t2_k=296. + .7 * np.cos(i / 11.), oat_k=265. + np.sin(i / 20.))
            expected = old.get_action(obs)
            actual, fallback = new.get_action(obs), disabled.get_action(obs)
            for key in expected:
                np.testing.assert_array_equal(expected[key], fallback[key])
                if i < 288:
                    np.testing.assert_array_equal(expected[key], actual[key])
            for key in actual:
                np.testing.assert_array_equal(actual[key], new.history[-1][0][key])
        new.reset()
        self.assertIsNone(new.observers)
        self.assertEqual(new.forecast_calls, 0)
        self.assertFalse(new.forecast_queue)

    def test_error_score_uses_two_calls_old_forecast(self):
        policy = EnsembleThermalPolicy(_make_meta(), None)
        obs = _make_obs(t1_k=294., t2_k=295.)
        policy.get_action(obs)
        two_calls_old = policy.forecast_queue[0].copy()
        policy.get_action(obs)
        temperature = obs[policy.t_indices].astype(float) * policy._zone_std + policy._zone_mean
        expected = .98 * policy.forecast_mse + .02 * (temperature - two_calls_old) ** 2
        policy.get_action(obs)
        np.testing.assert_array_equal(policy.forecast_mse, expected)


if __name__ == '__main__':
    unittest.main()
