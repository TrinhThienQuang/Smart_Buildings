import unittest
import numpy as np

from smart_buildings.learning.rolling_forecast_guard import (
    RollingForecastGuard, OnlineThermalValidation, ForecastSnapshot)
from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy
from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver
from smart_buildings.learning.historical_forcing_forecast import HistoricalForcingForecast
from smart_buildings.learning.filtered_hybrid_forecast import filtered_hybrid_weight
from test_adaptive_plant_policy import _make_meta, _make_obs


class RollingForecastGuardTests(unittest.TestCase):
    def test_future_sensor_target_cannot_update_guard(self):
        guard = RollingForecastGuard(2)
        with self.assertRaises(ValueError):
            guard.observe(now_step=12, origin_step=0, horizon=12,
                          phase='preparation', error=np.zeros(2))
        self.assertFalse(guard.decision('preparation')['eligible'])

    def test_preparation_requires_its_own_matured_history_and_can_revoke_trust(self):
        guard = RollingForecastGuard(2)
        for i in range(12):
            for h in (12, 36):
                guard.observe(now_step=i*50+h+1, origin_step=i*50, horizon=h,
                              phase='other', error=np.full(2, .1))
        self.assertFalse(guard.decision('preparation')['eligible'])
        self.assertTrue(guard.decision('other')['eligible'])
        for i in range(12, 24):
            for h in (12, 36):
                guard.observe(now_step=i*50+h+1, origin_step=i*50, horizon=h,
                              phase='preparation', error=np.full(2, .2))
        original = guard.decision('preparation')
        self.assertTrue(original['eligible'])
        for i in range(24, 26):
            for h in (12, 36):
                guard.observe(now_step=i*50+h+1, origin_step=i*50, horizon=h,
                              phase='preparation', error=np.array([.2, 2.]))
        self.assertFalse(guard.decision('preparation')['eligible'])
        self.assertTrue(original['eligible'])
        np.testing.assert_allclose(original['radii'][12], [.25, .25])

    def test_replay_sensor_lag_and_analytical_response_use_only_executed_intervals(self):
        meta = _make_meta()
        fast = FastThermalLoadPolicy(meta, None)
        slow = FilteredMassObserver(meta, None)
        forcing_model = HistoricalForcingForecast(meta, [fast.ahu_controllers[0]['oat_idx']], fast.tw_idx)
        validator = OnlineThermalValidation(fast, slow, forcing_model)
        obs = _make_obs(t1_k=295., t2_k=295.)
        forecast = {'outside': np.full((37, 1), 280.), 'occupants': np.zeros(37),
                    'comfort': np.zeros(37, dtype=bool), 'soon': np.zeros(37, dtype=bool),
                    'hour': np.arange(37)/12., 'day': np.zeros(37), 'water': np.full(37, 310.)}
        snapshot = ForecastSnapshot(0, obs.copy(), np.full(2, 295.), np.zeros(2), np.zeros(2),
                       np.tile([.5, .35, .1], (2, 1)), np.full(2, 295.),
                       np.tile([0., 0., .35, 0., 0., .2], (2, 1)), 1./48.,
                       forecast, validator.guard.decision('other'))
        off = {'continuous_action': np.full(fast.n_continuous, -1., dtype=np.float32),
               'discrete_action': np.zeros(fast.n_discrete, dtype=np.int32)}
        with self.assertRaises(ValueError):
            validator.record_command(1, off)
        validator.update(0, obs, np.full(2, 295.), issue=False)
        validator.pending.append(snapshot)
        validator.record_command(0, off)
        h = 12
        fast_truth = 295.+.1/(1.-.5)*(h-.5*(1.-.5**h)/(1.-.5))
        mass_truth = 295.+.2*h
        truth = (1.-filtered_hybrid_weight(h))*fast_truth+filtered_hybrid_weight(h)*mass_truth
        for step in range(1, 14):
            current = _make_obs(t1_k=truth if step == 13 else 295.,
                                t2_k=truth if step == 13 else 295.)
            _, matured = validator.update(step, current, np.full(2, 295.), issue=False)
            if step < 13:
                self.assertEqual(matured, [])
            else:
                self.assertEqual(len(matured), 1)
                np.testing.assert_allclose(matured[0]['error'], 0., atol=3e-5)
            if step < 13:
                command = off
                if step == 12:
                    # This command affects T13, not delayed T12 arriving at
                    # call13. A one-call indexing error would change the result.
                    command = {'continuous_action': np.ones(fast.n_continuous, dtype=np.float32),
                               'discrete_action': np.ones(fast.n_discrete, dtype=np.int32)}
                validator.record_command(step, command)


if __name__ == '__main__':
    unittest.main()
