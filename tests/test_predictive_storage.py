import unittest
import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.predictive_storage_policy import PredictiveStoragePolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class PredictiveStorageTests(unittest.TestCase):
    def test_disabled_planning_matches_aligned_controller(self):
        options = dict(setback_k=15., cooling_setback_k=15., water_temperature=350., comfort_margin=.1)
        old = AlignedBandPolicy(_make_meta(), None, **options)
        new = PredictiveStoragePolicy(_make_meta(), None, planning=False, **options)
        for i in range(60):
            active = int(15 <= i < 45)
            obs = _make_obs(comfort_now=active, comfort_soon=active, t1_k=295. + np.sin(i),
                            lo=294. if 16 <= i < 46 else 289., hi=297. if 16 <= i < 46 else 298.)
            a, b = old.get_action(obs), new.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_rollout_preserves_live_state_and_first_action(self):
        class Probe(PredictiveStoragePolicy):
            def _choose_profile(self, obs, remaining):
                before_theta = self.theta.copy()
                before_cov = self.covariance.copy()
                before_history = [(a['continuous_action'].copy(), o.copy()) for a, o in self.history]
                result = self._rollout_profile(self.probe_mode, obs, self.forcing_forecast.predict(12))
                np.testing.assert_array_equal(self.theta, before_theta)
                np.testing.assert_array_equal(self.covariance, before_cov)
                for (a, o), (old_a, old_o) in zip(self.history, before_history):
                    np.testing.assert_array_equal(a['continuous_action'], old_a)
                    np.testing.assert_array_equal(o, old_o)
                self.probed = True
                return self.probe_mode, {'selected': self.probe_mode, 'call': self.executed_calls, 'cost': result['cost']}
        for mode in ['baseline', 'hold_low']:
            meta = _make_meta()
            policy = Probe(meta, None, planning_warmup_steps=288, setback_k=15., cooling_setback_k=15.)
            policy.probe_mode = mode
            morning, evening = meta['morning_start_hour'], meta['evening_start_hour']
            indices = {name: i for i, name in enumerate(meta['observation_field_names'])}
            checked = False
            for step in range(360):
                hour = (step % 288) / 12.
                day = step // 288
                active = int(morning <= hour < evening)
                soon = int(morning <= (hour + 1.) % 24. < evening)
                obs = _make_obs(t1_k=300., t2_k=300., oat_k=303., comfort_now=active, comfort_soon=soon,
                                lo=294. if active else 289., hi=297. if active else 298.)
                for label, rad in [('hod', hour * 2. * np.pi / 24.), ('dow', day * 2. * np.pi / 7.)]:
                    obs[indices[label + '_sin_000']] = np.sin(rad)
                    obs[indices[label + '_cos_000']] = np.cos(rad)
                action = policy.get_action(obs)
                if getattr(policy, 'probed', False):
                    for key in action:
                        np.testing.assert_array_equal(action[key], policy.profile_first_actions[mode][key])
                    checked = True
                    break
            self.assertTrue(checked)


if __name__ == '__main__':
    unittest.main()
