import unittest
import numpy as np
from smart_buildings.learning.capacity_aware_thermal_policy import CapacityAwareThermalPolicy
from smart_buildings.learning.stored_cooling_policy import StoredCoolingPolicy
from test_adaptive_plant_policy import _make_meta,_make_obs


def capacity_meta():
    m=_make_meta();m['observation_field_names'] += ['VAV_1_supply_air_flowrate_setpoint','VAV_2_supply_air_flowrate_setpoint'];return m


class CapacityAwareTests(unittest.TestCase):
    def test_two_cubic_meters_preserves_existing_actions(self):
        meta=capacity_meta();base=StoredCoolingPolicy(meta,None);new=CapacityAwareThermalPolicy(meta,None)
        for t in [292.,298.,301.,294.,290.]:
            obs=np.r_[_make_obs(t1_k=t,t2_k=t+.2),[2.,2.]]
            expected=base.get_action(obs);actual=new.get_action(obs)
            for k in expected:np.testing.assert_array_equal(actual[k],expected[k])

    def test_physical_airflow_uses_individual_capacity_and_shared_limit(self):
        p=CapacityAwareThermalPolicy(capacity_meta(),None)
        a={'continuous_action':np.full(9,-1.),'discrete_action':np.array([1,1])}
        a['continuous_action'][1]=0.;a['continuous_action'][2]=.4
        a['continuous_action'][[5,7]]=0.
        obs=np.r_[_make_obs(),[1.,3.]]
        g,_,_=p._physical(a,obs,np.array([295.,295.]))
        np.testing.assert_allclose(g/1206,np.array([1.,3.])*.5*np.sqrt(.5))
        a['continuous_action'][1]=1.;a['continuous_action'][[5,7]]=1.
        g,_,_=p._physical(a,np.r_[_make_obs(),[20.,20.]],np.array([295.,295.]))
        self.assertAlmostEqual(g.sum()/1206,20.)

    def test_normalized_capacity_and_zero_capacity_are_supported(self):
        meta=capacity_meta();meta['observation_normalization_metadata']['supply_air_flowrate_setpoint']={'sample_mean':2.,'sample_std':2.}
        p=CapacityAwareThermalPolicy(meta,None)
        obs=np.r_[_make_obs(t1_k=301,t2_k=299),[-1.,.5]]
        np.testing.assert_array_equal(p._capacities(obs),[0.,3.])
        result=p.get_action(obs)
        self.assertTrue(np.isfinite(result['continuous_action']).all())
        self.assertLessEqual(abs(result['continuous_action']).max(),1.)


if __name__=='__main__':unittest.main()
