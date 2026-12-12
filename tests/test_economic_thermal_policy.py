"""Behavioral and physical invariants for the economic controller."""
import unittest
import numpy as np
from smart_buildings.learning.economic_thermal_policy import EconomicThermalPolicy
from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class EconomicThermalTests(unittest.TestCase):
    def test_water_flow_and_delivered_heat_survive_pressure_reset(self):
        obs = _make_obs(t1_k=292., t2_k=292., oat_k=260.)
        base = FastThermalLoadPolicy(_make_meta(), None)
        reset = EconomicThermalPolicy(_make_meta(), None)
        # Independent chosen plant command with two different coil loads.
        def allocation(*args):
            return (305., 200., .7, np.array([.3,.5]),
                    np.array([.2,.4]), np.array([294.,294.]))
        base._allocate = reset._allocate = allocation
        old, new = base.get_action(obs), reset.get_action(obs)
        valves = np.array([6,8])
        old_p = 10*(float(old['continuous_action'][4])+1)
        new_p = 10*(float(new['continuous_action'][4])+1)
        old_flow = .108*(old['continuous_action'][valves]+1)/2*np.sqrt(old_p)/3600
        new_flow = .108*(new['continuous_action'][valves]+1)/2*np.sqrt(new_p)/3600
        np.testing.assert_allclose(new_flow, old_flow, rtol=2e-6)
        self.assertLess(new_p, old_p*.17)
        # Water-side sensible heat and pump hydraulic power, in SI units.
        np.testing.assert_allclose(new_flow*1000*4180*(310-285),
                                   old_flow*1000*4180*(310-285), rtol=2e-6)
        self.assertLess(new_flow.sum()*new_p*1e5/.98,
                        old_flow.sum()*old_p*1e5/.98)
        np.testing.assert_array_equal(reset.history[-1][0]['continuous_action'],new['continuous_action'])

    def test_setback_does_not_relax_occupied_band(self):
        policy=EconomicThermalPolicy(_make_meta(),None,setback_k=5.,full_precondition=True)
        zone=policy.zones[0]
        night=_make_obs(comfort_now=0,comfort_soon=0,lo=289,hi=298)
        occupied=_make_obs()
        self.assertEqual(policy._zone_sensor_band(night,zone,289,298),(284.,303.))
        self.assertEqual(policy._zone_sensor_band(occupied,zone,294,297),(294.,297.))
        soon=_make_obs(comfort_now=0,comfort_soon=1,lo=289,hi=298)
        self.assertEqual(policy._effective_schedule_band(soon),(294.,297.,False,True))

    def test_state_reset_reproduces_initial_action(self):
        policy=EconomicThermalPolicy(_make_meta(),None,setback_k=5.,full_precondition=True)
        first=_make_obs(t1_k=292,t2_k=291)
        expected=policy.get_action(first)
        for t in [291,293,296,300,292]:
            action=policy.get_action(_make_obs(t1_k=t,t2_k=t+.1))
            self.assertEqual(action['continuous_action'].dtype,np.float32)
            self.assertTrue(np.isfinite(action['continuous_action']).all())
            self.assertLessEqual(abs(action['continuous_action']).max(),1.)
        policy.reset()
        for k,v in policy.get_action(first).items():np.testing.assert_array_equal(v,expected[k])


if __name__=='__main__':unittest.main()
