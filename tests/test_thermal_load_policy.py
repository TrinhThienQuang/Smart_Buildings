"""Check delay alignment against an independent synthetic thermal plant."""
from collections import deque
import unittest
import numpy as np

from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class ThermalLoadTests(unittest.TestCase):
    def test_observer_pairs_two_calls_old_action_with_delayed_sensor(self):
        policy = ThermalLoadPolicy(_make_meta(), None)
        policy._physical = lambda action, obs, start: (np.zeros(2), np.zeros(2), action['q'])
        rng = np.random.default_rng(71)
        q = rng.uniform(-1000, 1000, (90, 2))
        x = [np.full(2, 295.)]
        dx = np.zeros(2)
        last_q = np.zeros(2)
        for qi in q:
            dx = .55*dx+.35*(qi-last_q)/1000
            x.append(x[-1]+dx)
            last_q = qi
        x = np.asarray(x)
        for n in range(len(q)):
            observed = x[max(0, n-1)]
            now, free = policy._update(observed)
            if n >= 2:
                np.testing.assert_allclose(now, x[n], atol=1e-10)
                expected_free = x[n]+.55*(x[n]-x[n-1])-.35*q[n-1]/1000
                np.testing.assert_allclose(free, expected_free, atol=1e-10)
            policy.history.append(({'q': q[n]}, None))

    def test_actions_are_finite_bounded_and_reset_reproducible(self):
        policy = ThermalLoadPolicy(_make_meta(), None)
        first = _make_obs(t1_k=291., t2_k=300.)
        before = first.copy()
        action = policy.get_action(first)
        np.testing.assert_array_equal(first, before)
        for t in (294., 297., 290., 301., 292., 299.):
            a = policy.get_action(_make_obs(t1_k=t, t2_k=t-1))
            self.assertTrue(np.isfinite(a['continuous_action']).all())
            self.assertLessEqual(np.abs(a['continuous_action']).max(), 1)
            self.assertTrue(np.isin(a['discrete_action'], [0, 1]).all())
        policy.reset()
        repeated = policy.get_action(first)
        for k in action: np.testing.assert_array_equal(action[k], repeated[k])

    def test_airflow_floor_and_discharge_capacity(self):
        policy = ThermalLoadPolicy(_make_meta(), None)
        obs = _make_obs(t1_k=294., t2_k=294.)
        action = {'continuous_action': np.full(9, -1.), 'discrete_action': np.array([1, 1])}
        ctrl = policy.ahu_controllers[0]
        action['continuous_action'][ctrl['temp_idx']] = 1
        action['continuous_action'][ctrl['recirc_idx']] = 1
        action['continuous_action'][policy.water_pressure_idx] = 1
        for z in ctrl['zones']: action['continuous_action'][z['reheat_idx']] = 1
        g, ts, coil = policy._physical(action, obs, np.full(2, 294.))
        np.testing.assert_allclose(g, 1206*2*.1*np.sqrt(.1))
        self.assertTrue(np.all(ts+coil/g <= 308.15+1e-9))
        action['discrete_action'][0] = 0
        g, ts, coil = policy._physical(action, obs, np.full(2, 294.))
        np.testing.assert_array_equal(g, np.zeros(2))
        np.testing.assert_array_equal(coil, np.zeros(2))

    def test_heating_allocator_does_not_push_past_water_limited_peak(self):
        policy = ThermalLoadPolicy(_make_meta(), None, variant='load_v2')
        ctrl, inds = policy.ahu_controllers[0], policy.groups[0]
        result = policy._allocate(ctrl, inds, np.array([285., 287.]), np.array([285., 287.]),
                                  np.full(2, 294.25), np.full(2, 296.75), 310., 248.)
        self.assertIsNotNone(result)
        setpoint, pressure, recirc, damper, valve, pred = result
        flow = 2*damper*np.sqrt(pressure/2000)
        mixed = recirc*np.dot(flow, [285., 287.])/flow.sum()+(1-recirc)*248
        supply = min(setpoint, mixed)
        peak = 125.4*np.sqrt(20)*(310-supply)/(1206*(308.15-supply))
        self.assertLessEqual(flow.max(), peak+1e-3)
        self.assertTrue(np.all(pred > [285., 287.]))


if __name__ == '__main__': unittest.main()
