import copy
import unittest
import numpy as np
from smart_buildings.learning.two_source_thermal_observer import TwoSourceThermalObserver
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


def feed(model, step):
    obs = _make_obs(t1_k=281.+.12*step, t2_k=285.+np.sin(step/4), oat_k=260.)
    temperature = obs[model.t_indices]*model._zone_std+model._zone_mean
    result = model._update(temperature)
    command = {'continuous_action': np.full(model.n_continuous, -.5 if step%2 else 0., np.float32),
               'discrete_action': np.ones(model.n_discrete, np.int32)}
    model.history.append((command, obs.copy()))
    return result


class TwoSourceObserverTests(unittest.TestCase):
    def test_disabled_model_is_exact_original_including_reset(self):
        old = ThermalLoadPolicy(_make_meta(), None)
        new = TwoSourceThermalObserver(_make_meta(), None, two_sources=False)
        for step in range(65):
            for a,b in zip(feed(old,step),feed(new,step)):
                np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(old.theta,new.theta)
            np.testing.assert_array_equal(old.covariance,new.covariance)
        new.reset()
        self.assertIsNone(new.previous_coil)
        self.assertEqual(new.model_updates,0)
        with self.assertRaises(NotImplementedError):new.get_action(_make_obs())

    def test_unequal_source_transition_satisfies_implicit_heat_equation(self):
        rng = np.random.default_rng(1729)
        params = np.column_stack((rng.uniform(.1,.8,20),rng.uniform(.2,.6,20),
                                  rng.uniform(-.1,.1,20),rng.uniform(-.02,.02,20)))
        t,delta = rng.uniform(280.,305.,20),rng.uniform(-.5,.5,20)
        old_c,old_a = rng.uniform(0.,30000.,20),rng.uniform(-30000.,0.,20)
        g,supply,coil = rng.uniform(0.,2000.,20),rng.uniform(260.,295.,20),rng.uniform(0.,30000.,20)
        end = TwoSourceThermalObserver.transition(params,t,delta,old_c,old_a,g,supply,coil)
        bc,ba = TwoSourceThermalObserver.gains(params)
        rhs=params[:,0]*delta+bc*(coil-old_c)/1000.+ba*(g*(supply-end)-old_a)/1000.+params[:,3]
        np.testing.assert_allclose(end-t,rhs,atol=1e-12,rtol=0.)

    def test_last_command_does_not_update_parameters_until_two_call_maturity(self):
        first = TwoSourceThermalObserver(_make_meta(),None)
        for step in range(30):feed(first,step)
        second = copy.deepcopy(first)
        action,obs = second.history[-1]
        action['continuous_action'][[z['reheat_idx'] for z in second.zones]] = 1.
        feed(first,30);feed(second,30)
        np.testing.assert_array_equal(first.source_parameters,second.source_parameters)
        feed(first,31);feed(second,31)
        self.assertFalse(np.array_equal(first.source_parameters,second.source_parameters))

    def test_identified_source_gains_remain_positive_and_reset_equal(self):
        model = TwoSourceThermalObserver(_make_meta(),None)
        for step in range(100):
            now,free=feed(model,step)
            self.assertTrue(np.isfinite(np.r_[now,free]).all())
            for gain in model.gains(model.source_parameters):
                self.assertTrue(np.all((gain>=.03-1e-12)&(gain<=3.+1e-12)))
        model.reset()
        bc,ba=model.gains(model.source_parameters)
        np.testing.assert_array_equal(bc,ba)


if __name__=='__main__':unittest.main()
