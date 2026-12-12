import unittest
import numpy as np
from smart_buildings.learning.ramped_thermal_policy import RampedThermalPolicy
from test_adaptive_plant_policy import _make_meta,_make_obs


def clock(hour,*,soon=0,comfort=0,temp=310,day=1):
    o=_make_obs(t1_k=temp,t2_k=temp,comfort_now=comfort,comfort_soon=soon,lo=289 if not comfort else 294,hi=298 if not comfort else 297,oat_k=305)
    o[10:14]=[np.sin(hour*2*np.pi/24),np.cos(hour*2*np.pi/24),np.sin(day*2*np.pi/7),np.cos(day*2*np.pi/7)]
    return o


class RampedThermalTests(unittest.TestCase):
    def test_recovery_progresses_without_immediate_final_target(self):
        p=RampedThermalPolicy(_make_meta(),None,setback_k=15,cooling_setback_k=15,comfort_margin=.1)
        p.opening_phase=6.
        bounds=[]
        for hour,soon,temp in [(3,0,310),(4,0,308),(5,1,303)]:
            o=clock(hour,soon=soon,temp=temp);lo,hi,_,_=p._effective_schedule_band(o)
            zlo,zhi=p._zone_sensor_band(o,p.zones[0],lo,hi);bounds.append(zhi-.1)
            if soon:self.assertGreaterEqual(zlo+.1,294.0999)
        self.assertAlmostEqual(bounds[0],310,places=3)
        self.assertTrue(310>bounds[1]>bounds[2]>296.9)
        p._effective_schedule_band(clock(6,comfort=1,soon=1,temp=297))
        self.assertFalse(p.preparing);self.assertEqual(p.zone_recovery,{})

    def test_no_weekend_anticipation_and_no_phase_leak_on_reset(self):
        p=RampedThermalPolicy(_make_meta(),None)
        p.opening_phase=6.
        p._effective_schedule_band(clock(3,day=6));self.assertFalse(p.preparing)
        p.reset();self.assertIsNone(p.opening_phase);self.assertFalse(p.zone_recovery)


if __name__=='__main__':unittest.main()
