import unittest
import numpy as np
from test_adaptive_plant_policy import _make_meta, _make_obs
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.heating_timing_policy import HeatingTimingPolicy


class HeatingTimingTests(unittest.TestCase):
    def test_baseline_and_unknown_phase_are_exact(self):
        a = AlignedBandPolicy(_make_meta(), None)
        b = HeatingTimingPolicy(_make_meta(), None)
        c = HeatingTimingPolicy(_make_meta(), None, heating_timing='late_half_hour')
        for step in range(24):
            obs = _make_obs(t1_k=285.+step*.2, t2_k=298.-step*.1, oat_k=250.)
            x, y, z = a.get_action(obs), b.get_action(obs), c.get_action(obs)
            for k in x:
                np.testing.assert_array_equal(x[k], y[k])
                np.testing.assert_array_equal(x[k], z[k])

    def prepared(self, mode, remaining):
        p = HeatingTimingPolicy(_make_meta(), None, heating_timing=mode,
                               setback_k=15., comfort_margin=.1)
        p.preparing, p.opening_phase, p.remaining_hours = True, 6., remaining
        z = p.zones[0]
        p.observed_windows[True][z['vav_id']] = np.array([295., 298.])
        p.observed_windows[False][z['vav_id']] = np.array([290., 299.])
        obs = _make_obs(t1_k=280., t2_k=285., oat_k=250.)
        obs[p.comfort_now_idx] = 0.
        obs[p.comfort_soon_idx] = 1.
        obs[z['lo_idx']], obs[z['hi_idx']] = 290., 299.
        p.zone_recovery[z['vav_id']] = (299., 3.)
        return p, z, obs

    def test_half_hour_preserves_offsets_and_restores_original_target(self):
        p, z, obs = self.prepared('late_half_hour', .75)
        baseline = AlignedBandPolicy._zone_sensor_band(p, obs, z, 289., 298.)
        low, high = p._zone_sensor_band(obs, z, 289., 298.)
        self.assertAlmostEqual(low, 275.)
        self.assertEqual(high, baseline[1])
        p.remaining_hours = .5
        self.assertEqual(p._zone_sensor_band(obs, z, 289., 298.),
                         AlignedBandPolicy._zone_sensor_band(p, obs, z, 289., 298.))
        obs[p.comfort_now_idx] = 1.
        self.assertEqual(p._zone_sensor_band(obs, z, 294., 297.),
                         AlignedBandPolicy._zone_sensor_band(p, obs, z, 294., 297.))

    def test_ramp_has_no_heating_jump_at_start_and_reaches_zone_target(self):
        p, z, obs = self.prepared('ramp_one_hour', 1.)
        low, high = p._zone_sensor_band(obs, z, 289., 298.)
        self.assertAlmostEqual(low+.1, 280.)
        self.assertEqual(high, AlignedBandPolicy._zone_sensor_band(p, obs, z, 289., 298.)[1])
        p.remaining_hours = .5
        middle = p._zone_sensor_band(obs, z, 289., 298.)[0]+.1
        final = AlignedBandPolicy._zone_sensor_band(p, obs, z, 289., 298.)[0]+.1
        self.assertAlmostEqual(middle, (280.+final)/2.)
        p.remaining_hours = 0.
        self.assertAlmostEqual(p._zone_sensor_band(obs, z, 289., 298.)[0]+.1, final)
        self.assertEqual(p._zone_sensor_band(obs, z, 289., 298.)[1],
                         AlignedBandPolicy._zone_sensor_band(p, obs, z, 289., 298.)[1])


if __name__ == '__main__':
    unittest.main()
