import unittest
import numpy as np

from smart_buildings.learning.short_horizon_recovery_policy import ShortHorizonRecoveryPolicy
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver
from smart_buildings.learning.historical_forcing_forecast import HistoricalForcingForecast
from test_adaptive_plant_policy import _make_meta, _make_obs
from test_adaptive_weather_forecast import observation


class ShortHorizonRecoveryTests(unittest.TestCase):
    def test_disabled_planning_matches_aligned_controller(self):
        meta = _make_meta()
        options = dict(setback_k=15., comfort_margin=.1)
        old = AlignedBandPolicy(meta, None, **options)
        new = ShortHorizonRecoveryPolicy(meta, None, planning=False, **options)
        for i in range(70):
            obs = _make_obs(t1_k=281.+.2*i, t2_k=286.+.15*i, oat_k=260.,
                            comfort_now=int(20 <= i < 55), comfort_soon=int(10 <= i < 55))
            a, b = old.get_action(obs), new.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_deep_setback_preserves_original_first_unknown_night(self):
        meta = _make_meta()
        old = AlignedBandPolicy(meta, None, setback_k=15.)
        new = ShortHorizonRecoveryPolicy(meta, None, setback_k=30., planning=False)
        for i in range(12):
            obs = _make_obs(t1_k=270.-.1*i, t2_k=271.-.1*i, oat_k=260.,
                            comfort_now=0, comfort_soon=0)
            a, b = old.get_action(obs), new.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_heating_trajectory_retains_observed_zone_window(self):
        policy = ShortHorizonRecoveryPolicy(_make_meta(), None, planning=False, comfort_margin=.1)
        zone = policy.zones[0]
        policy.opening_phase = 6.
        policy.preparing = True
        policy.remaining_hours = 1.
        policy.preparation_profile = 'heating2'
        policy.observed_windows[True][zone['vav_id']] = np.array([295., 298.])
        policy.heating_trajectories[zone['vav_id']] = (281., 2.)
        obs = _make_obs(t1_k=281., comfort_now=0, comfort_soon=1)
        lo, _ = policy._zone_sensor_band(obs, zone, 289., 298.)
        self.assertAlmostEqual(lo+.1, (281.+295.1)/2.)

    def test_planned_first_action_matches_execution_and_horizon_is_bounded(self):
        meta = _make_meta()
        policy = ShortHorizonRecoveryPolicy(meta, None, planning=True,
                                            planning_warmup_steps=3000, planning_cpu_seconds=30.)
        for _ in range(4):
            policy.get_action(_make_obs(t1_k=281., t2_k=283., oat_k=260.,
                                       comfort_now=0, comfort_soon=0))
        forecaster = HistoricalForcingForecast(meta, [policy.ahu_controllers[0]['oat_idx']], policy.tw_idx)
        for step in range(337):
            forecaster.update(observation(meta, step, 260.))
        policy.forcing_forecast = forecaster
        policy.opening_phase = 6.
        policy.executed_calls = 3000
        obs = observation(meta, 336, 260.)
        obs[policy.t_indices] = (np.array([281., 283.])-policy._zone_mean)/policy._zone_std
        policy.get_action(obs)
        self.assertIsInstance(policy.slow_observer, FilteredMassObserver)
        self.assertEqual(len(policy.planning_records), 1)
        self.assertEqual(policy.planning_first_action_checks, 1)
        self.assertLessEqual(policy.planning_records[0]['horizon_steps'], 36)
        np.testing.assert_array_equal(policy.history[-1][1], obs)


if __name__ == '__main__':
    unittest.main()
