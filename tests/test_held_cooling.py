import unittest
import numpy as np
from smart_buildings.learning.held_cooling_policy import HeldCoolingPolicy
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs
from test_ramped_thermal import clock


class HeldCoolingTests(unittest.TestCase):
    def test_disabled_hold_is_action_exact_through_opening(self):
        options = dict(setback_k=15., cooling_setback_k=15., comfort_margin=.1)
        old = AlignedBandPolicy(_make_meta(), None, **options)
        new = HeldCoolingPolicy(_make_meta(), None, hold_cooling_hours=0., **options)
        old.opening_phase = new.opening_phase = 6.
        for p in (old, new): p.outside_history.extend([299., 315.]*144)
        for hour in [3., 4., 5., 6., 7., 8., 10., 19.]:
            obs = clock(hour, temp=310.-min(hour, 8.), soon=int(hour == 5.), comfort=int(6. <= hour < 19.))
            a, b = old.get_action(obs), new.get_action(obs)
            for key in a: np.testing.assert_array_equal(a[key], b[key])

    def test_only_existing_storage_is_held_then_released(self):
        p = HeldCoolingPolicy(_make_meta(), None, hold_cooling_hours=2.,
                              setback_k=15., cooling_setback_k=15., comfort_margin=.1)
        p.opening_phase = 6.
        p.outside_history.extend([299., 315.]*144)
        for hour, temp in [(3., 310.), (4., 305.), (5., 299.)]:
            p.get_action(clock(hour, temp=temp, soon=int(hour == 5.)))
        p.get_action(clock(6., temp=295., comfort=1, soon=1))
        self.assertTrue(p.held_cooling_targets)
        _, upper = p._zone_sensor_band(clock(6., temp=295., comfort=1, soon=1), p.zones[0], 294., 297.)
        self.assertAlmostEqual(upper-.25, 294.5)
        p.get_action(clock(8., temp=295., comfort=1, soon=1))
        self.assertFalse(p.held_cooling_targets)
        self.assertGreater(p.held_cooling_zone_calls, 0)
        p.reset()
        self.assertFalse(p.held_cooling_targets)

    def test_zone_lower_limit_prevents_cooling_below_shifted_comfort_band(self):
        p = HeldCoolingPolicy(_make_meta(), None, comfort_margin=.1)
        p.held_cooling_targets['VAV_1'] = 294.5
        obs = _make_obs(lo=296., hi=299.)
        lower, upper = p._zone_sensor_band(obs, p.zones[0], 296., 299.)
        self.assertGreaterEqual(upper-.25, lower+.25+.2-1e-10)
        self.assertLessEqual(upper-.25, 298.9)


if __name__ == '__main__': unittest.main()
