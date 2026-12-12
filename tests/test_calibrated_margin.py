import unittest
import numpy as np

from smart_buildings.learning.calibrated_margin_policy import CalibratedMarginPolicy
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class CalibratedMarginTests(unittest.TestCase):
    def test_disabled_matches_baseline_across_modes_and_temperatures(self):
        options = dict(comfort_margin=.1, setback_k=15., cooling_setback_k=15.)
        old = AlignedBandPolicy(_make_meta(), None, **options)
        new = CalibratedMarginPolicy(_make_meta(), None, calibrate_margins=False, **options)
        for i in range(90):
            obs = _make_obs(t1_k=285.+.15*i, t2_k=296.-.03*i, oat_k=300.,
                            comfort_now=int(15 <= i < 70), comfort_soon=int(5 <= i < 70))
            a, b = old.get_action(obs), new.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_margin_samples_require_two_call_delay(self):
        p = CalibratedMarginPolicy(_make_meta(), None, comfort_margin=.1)
        p.margin_context = True
        p.margin_predictions.append((np.array([294., 295.]), True))
        p._update(np.array([295., 296.]))
        self.assertEqual(len(p.margin_errors), 0)
        p.margin_predictions.append((np.array([295., 296.]), True))
        p._update(np.array([294.02, 294.96]))
        np.testing.assert_allclose(p.margin_errors[-1], [.02, -.04], atol=1e-12)

    def test_asymmetric_zone_margins_preserve_sensor_offsets_and_raw_history(self):
        p = CalibratedMarginPolicy(_make_meta(), None, comfort_margin=.1,
                                  margin_min_samples=4, margin_recent_samples=1)
        p.margin_errors.extend([np.array([.02, -.04]) for _ in range(4)])
        p.margin_session_samples = 2
        p.previous_margin_comfort = True
        p.margin_steady_steps = 100
        captured = []
        original = p._allocate
        def capture(ctrl, inds, now, free, lower, upper, tw, oat):
            captured.append((lower.copy(), upper.copy()))
            return original(ctrl, inds, now, free, lower, upper, tw, oat)
        p._allocate = capture
        obs = _make_obs(t1_k=295., t2_k=296., comfort_now=1, comfort_soon=1,
                        lo=294., hi=297.)
        p.get_action(obs)
        np.testing.assert_allclose(captured[0][0], [294.01, 294.05])
        np.testing.assert_allclose(captured[0][1], [296.97, 296.99])
        np.testing.assert_array_equal(p.history[-1][1], obs)
        self.assertGreater(p.calibrated_zone_calls, 0)
        p.get_action(_make_obs(comfort_now=0, comfort_soon=0))
        self.assertFalse(p.margin_context)
        self.assertEqual(p.margin_session_samples, 0)
        p.reset()
        self.assertEqual(len(p.margin_errors), 0)
        self.assertEqual(len(p.margin_predictions), 0)


if __name__ == '__main__':
    unittest.main()
