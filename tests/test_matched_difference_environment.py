import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from matched_difference_environment import MatchedDifferenceEnvironment


class MatchedDifferenceEnvironmentTests(unittest.TestCase):
    def environment(self):
        e=MatchedDifferenceEnvironment.__new__(MatchedDifferenceEnvironment)
        e.p=SimpleNamespace(t_indices=np.array([0,1]),tw_idx=2,_zone_std=5.,_zone_mean=295.,zones=[{},{}])
        e.baseline={'observations':np.array([[.1234567,-.7654321,60.,4.],[.2,-.6,999.,5.],[.3,-.5,777.,6.]],np.float32),
                    'actions':np.zeros((2,1),np.float32),'discrete':np.zeros((2,1),np.int32)}
        e.kept=np.array([0,1,2]);e.temps=e.baseline['observations'][:,:2].astype(float)*5.+295.
        e.t=0;e.water=100.;e.occupancy=np.array([[7.,3.],[1.,4.]])
        e.mappings={0:np.array([1,0])}
        class Field:
            delta=np.array([2.,4.])
            def room_delta(self):return self.delta.copy()
            def advance(self,end,old,new,mapping):
                self.delta=np.array([20.,40.]);return self.delta.copy()
        class Devices:
            calls=[]
            def evaluate(self,t,action,start,water):
                self.calls.append((t,start.copy(),water));return None,None,None,water+1.
        e.field=Field();e.devices=Devices();return e

    def test_feedback_sensor_has_start_delta_while_physical_end_advances(self):
        e=self.environment()
        with patch('matched_difference_environment.metered_reward',return_value=np.zeros(4)) as reward:
            obs,_,end,water=e.step({'continuous_action':np.zeros(1),'discrete_action':np.zeros(1)})
        np.testing.assert_allclose(end,e.temps[2]+[20.,40.])
        np.testing.assert_array_equal(obs[:2],(e.baseline['observations'][1,:2].astype(float)+np.array([2.,4.])/5.).astype(np.float32))
        np.testing.assert_array_equal(e.devices.calls[1][1],e.temps[1]+[2.,4.])
        self.assertEqual(e.devices.calls[1][2],100.)
        self.assertEqual(water,101.);self.assertEqual(obs[2],101.)
        self.assertNotEqual(obs[2],e.baseline['observations'][1,2])
        self.assertEqual(obs[3],0.)
        np.testing.assert_array_equal(reward.call_args.args[3],[7.,3.])

    def test_zero_delta_preserves_recorded_normalized_sensor_bits(self):
        e=self.environment();e.water=float(e.baseline['observations'][0,2])
        obs=e.project(0,np.zeros(2))
        np.testing.assert_array_equal(obs[:3],e.baseline['observations'][0,:3])
        self.assertEqual(obs[3],0.)


if __name__=='__main__':unittest.main()
