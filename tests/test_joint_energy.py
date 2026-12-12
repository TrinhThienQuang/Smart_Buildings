import unittest
import numpy as np
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.calibrated_margin_policy import CalibratedMarginPolicy
from smart_buildings.learning.heating_timing_policy import HeatingTimingPolicy
from smart_buildings.learning.pressure_frontier_policy import PressureFrontierPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class JointEnergyTests(unittest.TestCase):
    def observations(self, policy):
        previous = False
        for step in range(576):
            hour = step/12. % 24.
            comfortable = 6. <= hour < 19.
            obs = _make_obs(t1_k=289.+3.*np.sin(hour/24.*2*np.pi),
                            t2_k=292.+2.*np.cos(hour/24.*2*np.pi), oat_k=270.+5.*np.sin(hour/24.*2*np.pi))
            obs[policy.hod_sin_idx], obs[policy.hod_cos_idx] = np.sin(hour/24.*2*np.pi), np.cos(hour/24.*2*np.pi)
            obs[policy.comfort_now_idx] = comfortable
            obs[policy.comfort_soon_idx] = 5. <= hour < 18.
            if policy.occupancy_index is not None:
                count = 5. if 6.25 <= hour < 18. else 0.
                obs[policy.occupancy_index] = (count-policy.occupancy_mean)/policy.occupancy_std
            for z in policy.zones:
                if z['lo_idx'] is not None: obs[z['lo_idx']] = 294. if previous else 289.
                if z['hi_idx'] is not None: obs[z['hi_idx']] = 297. if previous else 298.
            previous = comfortable
            yield obs

    def compare(self, parent, joint):
        for obs in self.observations(parent):
            expected, actual = parent.get_action(obs), joint.get_action(obs)
            for k in expected: np.testing.assert_array_equal(expected[k], actual[k])
            np.testing.assert_array_equal(parent.theta, joint.theta)

    def test_all_disabled_is_exact_aligned_through_schedule_and_vacancy(self):
        self.compare(AlignedBandPolicy(_make_meta(), None),
                     JointEnergyPolicy(_make_meta(), None, calibrate_margins=False,
                                       heating_timing='baseline', pressure_frontier=False,
                                       vacancy_grace_steps=12))

    def test_single_enabled_components_reproduce_their_original_policies(self):
        combinations = [
            (CalibratedMarginPolicy, {'calibrate_margins': True, 'heating_timing': 'baseline', 'pressure_frontier': False}),
            (HeatingTimingPolicy, {'calibrate_margins': False, 'heating_timing': 'ramp_one_hour', 'pressure_frontier': False}),
            (PressureFrontierPolicy, {'calibrate_margins': False, 'heating_timing': 'baseline', 'pressure_frontier': True})]
        for cls, options in combinations:
            parent_options = {'heating_timing': 'ramp_one_hour'} if cls is HeatingTimingPolicy else {}
            self.compare(cls(_make_meta(), None, **parent_options),
                         JointEnergyPolicy(_make_meta(), None, vacancy_grace_steps=12, **options))

    def test_combined_history_keeps_actual_commands_and_valid_actions(self):
        p = JointEnergyPolicy(_make_meta(), None, comfort_margin=.1)
        for obs in self.observations(p):
            command = p.get_action(obs)
            self.assertTrue(np.isfinite(command['continuous_action']).all())
            self.assertLessEqual(np.max(np.abs(command['continuous_action'])), 1.)
            self.assertTrue(np.isin(command['discrete_action'], [0, 1]).all())
            for k in command: np.testing.assert_array_equal(command[k], p.history[-1][0][k])
            np.testing.assert_array_equal(obs, p.history[-1][1])
        self.assertGreater(p.calibrated_zone_calls, 0)
        self.assertGreater(p.heating_timing_zone_calls, 0)


if __name__ == '__main__':
    unittest.main()
