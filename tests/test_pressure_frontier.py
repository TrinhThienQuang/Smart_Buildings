import unittest
import numpy as np
from test_adaptive_plant_policy import _make_meta, _make_obs
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.pressure_frontier_policy import PressureFrontierPolicy


class PressureFrontierTests(unittest.TestCase):
    def test_disabled_keeps_action_and_identification_exact(self):
        a = AlignedBandPolicy(_make_meta(), None)
        b = PressureFrontierPolicy(_make_meta(), None, pressure_frontier=False)
        for step in range(48):
            obs = _make_obs(t1_k=289.+step*.18, t2_k=297.-step*.1, oat_k=270.+step*.3)
            x, y = a.get_action(obs), b.get_action(obs)
            for key in x:
                np.testing.assert_array_equal(x[key], y[key])
            np.testing.assert_array_equal(a.theta, b.theta)

    def test_augmented_choice_keeps_cost_and_actuator_bounds(self):
        a = AlignedBandPolicy(_make_meta(), None)
        b = PressureFrontierPolicy(_make_meta(), None)
        rng = np.random.default_rng(182)
        for _ in range(100):
            now = rng.uniform(280., 310., 2)
            free = now + rng.uniform(-2., 2., 2)
            lo, hi = np.full(2, 294.1), np.full(2, 296.9)
            tw, oat = 350., rng.uniform(240., 315.)
            args = (a.ahu_controllers[0], a.groups[0], now, free, lo, hi, tw, oat)
            old, new = a._allocate(*args), b._allocate(*args)
            bb = b.theta[:, 1]/1000.
            self.assertLessEqual(b._physical_solution(new, bb, now, free, lo, hi, tw, oat)[0],
                                 b._physical_solution(old, bb, now, free, lo, hi, tw, oat)[0]+1e-9)
            if new is not None:
                self.assertTrue(200. <= new[1] <= 2000.)
                self.assertTrue(np.all((new[3] >= .1-1e-12) & (new[3] <= 1.+1e-12)))
                self.assertTrue(np.all((new[4] >= 0.) & (new[4] <= 1.+1e-12)))
        self.assertGreater(b.pressure_frontier_choices, 0)

    def test_physical_prediction_matches_executed_command_equation(self):
        b = PressureFrontierPolicy(_make_meta(), None)
        allocate = b._allocate
        records = []
        def capture(ctrl, inds, now, free, lower, upper, tw, oat):
            result = allocate(ctrl, inds, now, free, lower, upper, tw, oat)
            _, prediction = b._physical_solution(result, b.theta[inds, 1]/1000.,
                                                 now, free, lower, upper, tw, oat)
            records.append((inds.copy(), prediction.copy()))
            return result
        b._allocate = capture
        for step in range(36):
            records.clear()
            obs = _make_obs(t1_k=285.+step*.2, t2_k=298.-step*.1, oat_k=250.)
            action = b.get_action(obs)
            now, free = b.diagnostic['now'], b.diagnostic['free']
            g, ts, coil = b._physical(action, obs, now)
            bb = b.theta[:, 1]/1000.
            expected = (free+bb*(coil+g*ts))/(1.+bb*g)
            for inds, prediction in records:
                np.testing.assert_allclose(expected[inds], prediction, rtol=0., atol=3e-5)
            self.assertTrue(np.all(np.abs(action['continuous_action']) <= 1.))


if __name__ == '__main__':
    unittest.main()
