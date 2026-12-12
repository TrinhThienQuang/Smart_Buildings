import unittest
import numpy as np

from smart_buildings.learning.adaptive_weather_forecast import AdaptiveWeatherForecast
from smart_buildings.learning.historical_forcing_forecast import HistoricalForcingForecast
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


def observation(meta, step, outside):
    tick, day = step%288, step//288
    hour = tick/12.
    obs = _make_obs(oat_k=outside, comfort_now=int(6.<=hour<18.),
                    comfort_soon=int(6.<=hour+1.<18.))
    names = {n: i for i, n in enumerate(meta['observation_field_names'])}
    for label, angle in [('hod', hour*2*np.pi/24), ('dow', day*2*np.pi/7)]:
        obs[names[label+'_sin_000']], obs[names[label+'_cos_000']] = np.sin(angle), np.cos(angle)
    return obs


class AdaptiveWeatherTests(unittest.TestCase):
    def test_disabled_weather_preserves_full_historical_forecast(self):
        meta = _make_meta(); p = VacancyAwareThermalPolicy(meta, None)
        args = (meta, [p.ahu_controllers[0]['oat_idx']], p.tw_idx)
        old, new = HistoricalForcingForecast(*args), AdaptiveWeatherForecast(*args, adaptive_weather=False)
        for step in range(600):
            obs = observation(meta, step, 290.+3*np.sin(step/45.)+.001*step)
            old.update(obs); new.update(obs)
        a, b = old.predict(216), new.predict(216)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])

    def test_only_matured_forecasts_update_each_lead(self):
        meta = _make_meta(); p = VacancyAwareThermalPolicy(meta, None)
        f = AdaptiveWeatherForecast(meta, [p.ahu_controllers[0]['oat_idx']], p.tw_idx)
        for step in range(289):
            f.update(observation(meta, step, 290.))
        np.testing.assert_array_equal(f.weather_samples, 0)
        f.update(observation(meta, 289, 291.))
        np.testing.assert_array_equal(f.weather_samples, np.r_[1, np.zeros(35)])
        f.update(observation(meta, 290, 292.))
        np.testing.assert_array_equal(f.weather_samples, np.r_[2, 1, np.zeros(34)])
        self.assertAlmostEqual(f.weather_mse[0, 0, 0], .99*1.+.01)
        self.assertAlmostEqual(f.weather_mse[1, 0, 0], .99*1.+.01*4.)
        now = f.predict(36)['outside'][0]
        np.testing.assert_array_equal(now, [292.])

    def test_observed_front_improves_one_hour_prediction_without_future_data(self):
        meta = _make_meta(); p = VacancyAwareThermalPolicy(meta, None)
        args = (meta, [p.ahu_controllers[0]['oat_idx']], p.tw_idx)
        old, new = HistoricalForcingForecast(*args), AdaptiveWeatherForecast(*args)
        for step in range(850):
            outside = 280.+max(0, step-600)/24.
            obs = observation(meta, step, outside)
            old.update(obs); new.update(obs)
        truth_one_hour_later = 280.+(849+12-600)/24.
        self.assertLess(abs(new.predict(12)['outside'][12, 0]-truth_one_hour_later),
                        abs(old.predict(12)['outside'][12, 0]-truth_one_hour_later))
        # Schedule, water and distant weather are inherited verbatim.
        a, b = old.predict(72), new.predict(72)
        for key in ['comfort', 'soon', 'occupants', 'water', 'hour', 'day']:
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a['outside'][37:], b['outside'][37:])


if __name__ == '__main__':
    unittest.main()
