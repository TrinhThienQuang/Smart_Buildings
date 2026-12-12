import unittest
import numpy as np
from smart_buildings.learning.predictive_schedule_thermal_policy import PredictiveScheduleThermalPolicy
from test_adaptive_plant_policy import _make_meta,_make_obs


def clock_obs(hour,day,*,soon=False):
    obs=_make_obs(comfort_now=0,comfort_soon=float(soon),lo=289,hi=298)
    obs[10:14]=[np.sin(hour*2*np.pi/24),np.cos(hour*2*np.pi/24),
                np.sin(day*2*np.pi/7),np.cos(day*2*np.pi/7)]
    return obs


class PredictiveScheduleTests(unittest.TestCase):
    def test_learns_observed_opening_and_respects_weekend(self):
        p=PredictiveScheduleThermalPolicy(_make_meta(),None,setback_k=15,full_precondition=True)
        self.assertFalse(p._effective_schedule_band(clock_obs(11,0))[3])
        p._effective_schedule_band(clock_obs(13,0,soon=True))
        p._effective_schedule_band(clock_obs(20,0))
        lo,hi,comfort,soon=p._effective_schedule_band(clock_obs(11,1))
        self.assertTrue(soon);self.assertFalse(comfort)
        self.assertEqual((lo,hi),(294.,297.))
        self.assertFalse(p._effective_schedule_band(clock_obs(11,6))[3])

    def test_schedule_weekday_crosses_observation_midnight(self):
        p=PredictiveScheduleThermalPolicy(_make_meta(),None,setback_k=15,full_precondition=True)
        # Observed Sunday22:00 is scheduled Monday06:00 in this offset.
        p._effective_schedule_band(clock_obs(21,6,soon=True))
        p._effective_schedule_band(clock_obs(12,0))
        self.assertTrue(p._effective_schedule_band(clock_obs(20,6))[3])
        self.assertFalse(p._effective_schedule_band(clock_obs(20,4))[3])

    def test_new_episode_does_not_retain_schedule_phase(self):
        p=PredictiveScheduleThermalPolicy(_make_meta(),None,full_precondition=True)
        p._effective_schedule_band(clock_obs(13,0,soon=True));p.reset()
        self.assertIsNone(p.observed_opening_phase)
        self.assertFalse(p._effective_schedule_band(clock_obs(11,1))[3])


if __name__=='__main__':unittest.main()
