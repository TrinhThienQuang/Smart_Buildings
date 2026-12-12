import unittest
import numpy as np
from smart_buildings.learning.triggered_heating_recovery_policy import TriggeredHeatingRecoveryPolicy
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from test_adaptive_plant_policy import _make_meta
from test_ramped_thermal import clock


class TriggeredHeatingTests(unittest.TestCase):
    def test_unknown_first_night_and_disabled_original_setback_match(self):
        old = AlignedBandPolicy(_make_meta(), None, setback_k=15., cooling_setback_k=15., comfort_margin=.1)
        new = TriggeredHeatingRecoveryPolicy(_make_meta(), None, setback_k=30., cooling_setback_k=15., comfort_margin=.1)
        for hour in [0., 1., 2., 3.]:
            obs = clock(hour, temp=270.)
            obs[6] = 260.
            a, b = old.get_action(obs), new.get_action(obs)
            for key in a: np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(new.night_debt.any())
        new = TriggeredHeatingRecoveryPolicy(_make_meta(), None, setback_k=15.,
                           cooling_setback_k=15., comfort_margin=.1, trigger_heating=False)
        old.reset()
        for hour in [3., 4., 5., 6., 12., 19.]:
            obs = clock(hour, temp=282., soon=int(hour == 5.), comfort=int(6. <= hour < 19.))
            a, b = old.get_action(obs), new.get_action(obs)
            for key in a: np.testing.assert_array_equal(a[key], b[key])

    def test_mild_night_has_no_early_heating_change(self):
        options = dict(setback_k=30., cooling_setback_k=15., comfort_margin=.1)
        old, new = AlignedBandPolicy(_make_meta(), None, **options), TriggeredHeatingRecoveryPolicy(_make_meta(), None, **options)
        old.opening_phase = new.opening_phase = 6.
        for hour in [2., 3., 4., 5., 6., 12.]:
            obs = clock(hour, temp=284., soon=int(hour == 5.), comfort=int(hour >= 6.))
            a, b = old.get_action(obs), new.get_action(obs)
            for key in a: np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(new.heating_trigger_zone_calls, 0)

    def test_observed_debt_enables_ahu_recovery_and_clears_at_opening(self):
        p = TriggeredHeatingRecoveryPolicy(_make_meta(), None, comfort_margin=.1, cooling_setback_k=15.)
        p.opening_phase = 6.
        obs = clock(2., temp=272.)
        obs[3] = (280.-295.)/2.
        obs[6] = 260.
        p.get_action(obs)
        np.testing.assert_array_equal(p.night_debt, [True, False])
        np.testing.assert_array_equal(p.recovery_enabled, [True, True])
        p.get_action(clock(3., temp=272.))
        self.assertEqual(len(p.heating_trajectories), 2)
        self.assertGreater(p.heating_trigger_zone_calls, 0)
        p.get_action(clock(6., temp=294.1, comfort=1, soon=1))
        self.assertFalse(p.night_debt.any())
        self.assertEqual(p.heating_trajectories, {})
        p.reset()
        self.assertIsNone(p.night_debt)


if __name__ == '__main__': unittest.main()
