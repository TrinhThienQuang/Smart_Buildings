import unittest
import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class AlignedBandTests(unittest.TestCase):
    def test_transition_uses_current_mode_without_changing_raw_history(self):
        policy = AlignedBandPolicy(_make_meta(), None, comfort_margin=.1)
        eco = _make_obs(comfort_now=0, comfort_soon=0, lo=289., hi=298.)
        policy.get_action(eco)
        policy.get_action(eco)
        captured = []
        original = policy._allocate
        def capture(ctrl, inds, now, free, lower, upper, tw, oat):
            captured.append((lower.copy(), upper.copy()))
            return original(ctrl, inds, now, free, lower, upper, tw, oat)
        policy._allocate = capture
        stale = _make_obs(comfort_now=1, comfort_soon=1, lo=289., hi=298.)
        policy.get_action(stale)
        np.testing.assert_allclose(captured[0][0], 294.1)
        np.testing.assert_allclose(captured[0][1], 296.9)
        np.testing.assert_array_equal(policy.history[-1][1], stale)
        self.assertGreater(policy.band_corrections, 0)
        policy.reset()
        self.assertIsNone(policy.previous_comfort_flag)
        self.assertEqual(policy.band_corrections, 0)

    def test_disabled_matches_original_through_mode_changes(self):
        options = dict(comfort_margin=.1, setback_k=15., cooling_setback_k=15.)
        new = AlignedBandPolicy(_make_meta(), None, align_bands=False, **options)
        old = VacancyAwareThermalPolicy(_make_meta(), None, **options)
        for i in range(40):
            comfort = int(10 <= i < 30)
            obs = _make_obs(comfort_now=comfort, comfort_soon=comfort,
                            lo=294. if 11 <= i < 31 else 289., hi=297. if 11 <= i < 31 else 298.)
            a, b = new.get_action(obs), old.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_zone_offsets_survive_first_opening(self):
        policy = AlignedBandPolicy(_make_meta(), None, comfort_margin=.1)
        eco = _make_obs(comfort_now=0, comfort_soon=0, lo=290., hi=299.)
        policy.get_action(eco)
        policy.get_action(eco)
        stale = _make_obs(comfort_now=1, comfort_soon=1, lo=290., hi=299.)
        policy.band_transition = True
        lo, hi = policy._zone_sensor_band(stale, policy.zones[0], 294., 297.)
        self.assertAlmostEqual(lo + .25, 295.1)
        self.assertAlmostEqual(hi - .25, 297.9)


if __name__ == '__main__':
    unittest.main()
