import unittest
import numpy as np
from smart_buildings.learning.historical_forcing_forecast import HistoricalForcingForecast
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class HistoricalForecastTests(unittest.TestCase):
    def test_weather_uses_previous_day_shape_and_observed_level_offset(self):
        meta = _make_meta()
        policy = VacancyAwareThermalPolicy(meta, None)
        f = HistoricalForcingForecast(meta, [policy.ahu_controllers[0]['oat_idx']], policy.tw_idx)
        names = {name: i for i, name in enumerate(meta['observation_field_names'])}
        for step in range(301):
            tick, day = step % 288, step // 288
            hour = tick / 12.
            obs = _make_obs(oat_k=300. + 3. * np.sin(tick * 2. * np.pi / 288.) + 2. * day,
                            comfort_now=int(6. <= hour < 18.), comfort_soon=int(6. <= hour + 1. < 18.))
            for label, rad in [('hod', hour * 2. * np.pi / 24.), ('dow', day * 2. * np.pi / 7.)]:
                obs[names[label + '_sin_000']] = np.sin(rad)
                obs[names[label + '_cos_000']] = np.cos(rad)
            f.update(obs)
        self.assertTrue(f.ready)
        forecast = f.predict(36)
        expected = 302. + 3. * np.sin((12 + np.arange(37)) * 2. * np.pi / 288.)
        np.testing.assert_allclose(forecast['outside'][:, 0], expected, atol=5e-5)
        applied = f.apply(obs, forecast, 12)
        self.assertAlmostEqual(applied[names['hod_sin_000']], np.sin(2. * 2. * np.pi / 24.))
        np.testing.assert_array_equal(forecast['outside'][0], np.asarray(obs)[f.oat_indices])

    def test_weekday_is_interpreted_in_learned_schedule_clock(self):
        meta = _make_meta()
        policy = VacancyAwareThermalPolicy(meta, None)
        f = HistoricalForcingForecast(meta, [policy.ahu_controllers[0]['oat_idx']], policy.tw_idx)
        # Sunday20UTC, schedule offset+8hours means Sunday12 locally.
        f.offset_tick = 96
        row = np.array([303., 0., 0., 0., 240., 6., 310.])
        f.records.extend([row.copy() for _ in range(289)])
        forecast = f.predict(216)
        self.assertFalse(forecast['comfort'][48])  # Monday00UTC is Sunday16 local.
        self.assertTrue(forecast['comfort'][216])  # Monday14UTC is Monday06 local.


if __name__ == '__main__':
    unittest.main()
