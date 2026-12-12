import unittest
import numpy as np
from smart_buildings.learning.night_band_thermal_policy import NightBandThermalPolicy
from test_adaptive_plant_policy import _make_meta,_make_obs


class NightBandTests(unittest.TestCase):
    def test_heating_and_cooling_setbacks_are_independent(self):
        p=NightBandThermalPolicy(_make_meta(),None,setback_k=15,cooling_setback_k=2)
        o=_make_obs(comfort_now=0,comfort_soon=0,lo=289,hi=298)
        self.assertEqual(p._zone_sensor_band(o,p.zones[0],289,298),(274.,300.))
        o=_make_obs()
        self.assertEqual(p._zone_sensor_band(o,p.zones[0],294,297),(294.,297.))

    def test_water_target_uses_current_cold_evidence_and_retains_history(self):
        p=NightBandThermalPolicy(_make_meta(),None,water_temperature=350,demand_water=True)
        hot=p.get_action(_make_obs(oat_k=305))
        self.assertEqual(hot['continuous_action'][3],-1.)
        cold=p.get_action(_make_obs(oat_k=260))
        self.assertEqual(cold['continuous_action'][3],1.)
        next_action=p.get_action(_make_obs(oat_k=305))
        self.assertEqual(next_action['continuous_action'][3],1.)
        np.testing.assert_array_equal(p.history[-1][0]['continuous_action'],next_action['continuous_action'])
        p.reset()
        self.assertFalse(p.cold_water_demand)
        self.assertEqual(p.get_action(_make_obs(oat_k=305))['continuous_action'][3],-1.)


if __name__=='__main__':unittest.main()
