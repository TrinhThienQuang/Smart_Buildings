import unittest
import numpy as np
from smart_buildings.learning.economizer_precool_policy import EconomizerPrecoolPolicy
from test_adaptive_plant_policy import _make_meta,_make_obs


class EconomizerPrecoolTests(unittest.TestCase):
    def test_only_hot_zone_is_precooled_when_outside_air_is_cool(self):
        p=EconomizerPrecoolPolicy(_make_meta(),None,full_precondition=True,setback_k=15)
        obs=_make_obs(t1_k=300,t2_k=295,oat_k=290,comfort_now=0,comfort_soon=1,lo=289,hi=298)
        lo,hi,_,_=p._effective_schedule_band(obs)
        hot=p._zone_sensor_band(obs,p.zones[0],lo,hi)
        other=p._zone_sensor_band(obs,p.zones[1],lo,hi)
        self.assertEqual(hot[1],295.)
        self.assertEqual(other[1],298.)

    def test_no_precooling_trigger_with_hot_outside_air(self):
        p=EconomizerPrecoolPolicy(_make_meta(),None,full_precondition=True)
        obs=_make_obs(t1_k=300,t2_k=300,oat_k=305,comfort_now=0,comfort_soon=1)
        lo,hi,_,_=p._effective_schedule_band(obs)
        self.assertEqual(p._zone_sensor_band(obs,p.zones[0],lo,hi)[1],297.)
        self.assertEqual(p.precool_zones,set())

    def test_occupied_mode_and_reset_clear_storage_requests(self):
        p=EconomizerPrecoolPolicy(_make_meta(),None,full_precondition=True)
        obs=_make_obs(t1_k=300,t2_k=300,oat_k=290,comfort_now=0,comfort_soon=1)
        lo,hi,_,_=p._effective_schedule_band(obs);p._zone_sensor_band(obs,p.zones[0],lo,hi)
        self.assertTrue(p.precool_zones)
        p._effective_schedule_band(_make_obs())
        self.assertFalse(p.precool_zones)
        p.precool_zones.add('VAV_1');p.reset();self.assertFalse(p.precool_zones)

    def test_early_free_cooling_window_does_not_start_heating_to_comfort(self):
        p=EconomizerPrecoolPolicy(_make_meta(),None,full_precondition=True,setback_k=15)
        p.observed_opening_phase=14.
        obs=_make_obs(t1_k=280,t2_k=280,oat_k=260,comfort_now=0,comfort_soon=0,lo=289,hi=298)
        obs[10:14]=[0,-1,np.sin(2*np.pi/7),np.cos(2*np.pi/7)]
        lo,hi,comfort,soon=p._effective_schedule_band(obs)
        self.assertEqual((lo,hi,comfort,soon),(274.,313.,False,True))
        action=p.get_action(obs)
        self.assertEqual(action['discrete_action'][1],0)


if __name__=='__main__':unittest.main()
