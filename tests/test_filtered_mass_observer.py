import unittest
import numpy as np

from smart_buildings.learning.bounded_mass_observer import BoundedMassObserver
from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver
from test_adaptive_plant_policy import _make_meta, _make_obs


class FilteredMassTests(unittest.TestCase):
    def test_disabled_filter_is_exact_through_temperature_and_command_changes(self):
        meta = _make_meta()
        base, new = BoundedMassObserver(meta, None), FilteredMassObserver(meta, None, filter_mass=False)
        for i in range(40):
            obs = _make_obs(t1_k=294. + .02*i, t2_k=295. + np.sin(i/5), oat_k=260.+i)
            command = {'continuous_action': np.full(base.n_continuous, -.5 if i%3 else .5,
                                                    dtype=np.float32),
                       'discrete_action': np.ones(base.n_discrete, dtype=np.int32)}
            results = []
            for model in (base, new):
                model.current_observation = obs
                t = obs[model.t_indices]*model._zone_std+model._zone_mean
                results.append(model._update(t))
                model.history.append((command, obs.copy()))
            for x, y in zip(*results):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(new.mass_parameters, base.mass_parameters)
            np.testing.assert_array_equal(new.mass_temperature, base.mass_temperature)

    def test_innovation_direction_bound_and_unobservable_state(self):
        correction, posterior = FilteredMassObserver.correction(
            np.array([4., 4., 4.]), np.array([.2, .2, 0.]), np.array([.1, -10., 100.]))
        self.assertGreater(correction[0], 0.)
        self.assertEqual(correction[1], -.5)
        self.assertEqual(correction[2], 0.)
        self.assertTrue((posterior >= 0.).all())
        self.assertTrue((posterior <= 4.).all())

    def test_repeated_observations_update_finitely_and_reset_discards_filter_state(self):
        model = FilteredMassObserver(_make_meta(), None)
        for i in range(60):
            obs = _make_obs(t1_k=294.+.01*i, t2_k=295.+.02*i, oat_k=270.)
            model.current_observation = obs
            t = obs[model.t_indices]*model._zone_std+model._zone_mean
            now, free = model._update(t)
            self.assertTrue(np.isfinite(np.r_[now, free, model.mass_variance]).all())
            self.assertLessEqual(abs(model.last_mass_correction).max(), .5)
            command = {'continuous_action': np.full(model.n_continuous, -1., dtype=np.float32),
                       'discrete_action': np.zeros(model.n_discrete, dtype=np.int32)}
            model.history.append((command, obs.copy()))
        self.assertGreater(abs(model.last_mass_correction).max(), 0.)
        model.reset()
        np.testing.assert_array_equal(model.mass_variance, [4., 4.])
        self.assertIsNone(model.mass_temperature)
        with self.assertRaises(NotImplementedError):
            model.get_action(obs)


if __name__ == '__main__':
    unittest.main()
