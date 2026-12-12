import unittest
import numpy as np

from smart_buildings.learning.stored_cooling_policy import StoredCoolingPolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class VacancyAwareTests(unittest.TestCase):
    def make(self, normalized=False):
        meta = _make_meta()
        meta['observation_field_names'].append('num_occupants')
        if normalized:
            meta['observation_normalization_metadata']['num_occupants'] = {'sample_mean': 10., 'sample_std': 5.}
        return VacancyAwareThermalPolicy(meta, None, setback_k=15, cooling_setback_k=15,
                                         comfort_margin=.1, vacancy_grace_steps=12)

    def test_grace_then_relaxation_and_immediate_return(self):
        p = self.make()
        obs = np.r_[_make_obs(), 0.]
        original = obs.copy()
        for _ in range(11):
            p.get_action(obs)
            self.assertFalse(p.observed_vacant)
        p.get_action(obs)
        self.assertTrue(p.observed_vacant)
        lo, hi, comfort, soon = p._effective_schedule_band(obs)
        self.assertFalse(comfort or soon)
        self.assertEqual(p._zone_sensor_band(obs, p.zones[0], lo, hi), (274., 313.))
        np.testing.assert_array_equal(obs, original)
        obs[-1] = 1.
        p.get_action(obs)
        self.assertFalse(p.observed_vacant)
        self.assertTrue(p._effective_schedule_band(obs)[2])
        p.reset()
        self.assertEqual(p.empty_comfort_steps, 0)

    def test_only_consecutive_scheduled_zero_counts_trigger(self):
        p = self.make(normalized=True)
        for i in range(30):
            p.get_action(np.r_[_make_obs(), -2. if i % 2 else -1.8])
        self.assertFalse(p.observed_vacant)
        for _ in range(12):
            p.get_action(np.r_[_make_obs(), -2.])
        self.assertTrue(p.observed_vacant)
        p.get_action(np.r_[_make_obs(comfort_now=0, comfort_soon=1), -2.])
        self.assertFalse(p.observed_vacant)

    def test_missing_count_preserves_parent_actions(self):
        meta = _make_meta()
        parent = StoredCoolingPolicy(meta, None)
        candidate = VacancyAwareThermalPolicy(meta, None)
        for i in range(20):
            obs = _make_obs(t1_k=291 + i * .2)
            expected, actual = parent.get_action(obs), candidate.get_action(obs)
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])


if __name__ == '__main__':
    unittest.main()
