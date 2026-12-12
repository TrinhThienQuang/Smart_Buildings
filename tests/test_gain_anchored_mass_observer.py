import unittest
import numpy as np

from smart_buildings.learning.gain_anchored_mass_observer import GainAnchoredMassObserver
from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver
from test_adaptive_plant_policy import _make_meta, _make_obs


class GainAnchoredMassTests(unittest.TestCase):
    def test_disabled_anchor_matches_original_filtered_observer(self):
        old = FilteredMassObserver(_make_meta(), None)
        new = GainAnchoredMassObserver(_make_meta(), None, gain_anchor=False)
        for step in range(60):
            obs = _make_obs(t1_k=280.+.15*step, t2_k=286.+np.sin(step), oat_k=260.)
            command = {'continuous_action': np.full(old.n_continuous, -.5, dtype=np.float32),
                       'discrete_action': np.ones(old.n_discrete, dtype=np.int32)}
            predictions = []
            for model in (old, new):
                model.current_observation = obs
                t = obs[model.t_indices]*model._zone_std+model._zone_mean
                predictions.append(model._update(t))
                model.history.append((command, obs.copy()))
            for a, b in zip(*predictions):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(old.mass_parameters, new.mass_parameters)

    def test_fast_gain_identity_holds_after_identification_and_reset(self):
        model = GainAnchoredMassObserver(_make_meta(), None)
        for step in range(80):
            obs = _make_obs(t1_k=280.+.1*step, t2_k=289.+.5*np.sin(step/5), oat_k=260.)
            model.current_observation = obs
            t = obs[model.t_indices]*model._zone_std+model._zone_mean
            now, free = model._update(t)
            ae, am, b, _, _, _ = model.mass_parameters.T
            np.testing.assert_allclose(b/(1.+ae+am), model.gain_observer.theta[:, 1], rtol=1e-14)
            self.assertTrue(np.isfinite(np.r_[now, free]).all())
            command = {'continuous_action': np.full(model.n_continuous, 0. if step%2 else -.5,
                                                     dtype=np.float32),
                       'discrete_action': np.ones(model.n_discrete, dtype=np.int32)}
            model.history.append((command, obs.copy()))
        model.reset()
        self.assertIsNone(model.gain_observer)
        with self.assertRaises(NotImplementedError):
            model.get_action(obs)

    def test_anchored_inverse_matches_full_implicit_transition(self):
        rng = np.random.default_rng(483)
        parameters = rng.uniform(.01, .3, size=(20, 6))
        gain = rng.uniform(.05, .6, 20)
        parameters[:, 2] = gain*(1.+parameters[:, 0]+parameters[:, 1])
        t, mass, outside = [rng.uniform(275., 300., 20) for _ in range(3)]
        g, coil, supply = rng.uniform(0., 1500., 20), rng.uniform(0., 25000., 20), np.full(20, 285.)
        zero = np.zeros(20)
        free = GainAnchoredMassObserver.transition(parameters, t, mass, zero, zero, zero,
                                                  outside, 1., 2.)
        expected = (free+gain*(coil+g*supply)/1000.)/(1.+gain*g/1000.)
        actual = GainAnchoredMassObserver.transition(parameters, t, mass, g, supply, coil,
                                                    outside, 1., 2.)
        np.testing.assert_allclose(actual, expected, rtol=1e-14)


if __name__ == '__main__':
    unittest.main()
