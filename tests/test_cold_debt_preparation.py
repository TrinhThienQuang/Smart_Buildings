import unittest
import numpy as np
from test_adaptive_plant_policy import _make_meta
from test_ramped_thermal import clock
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy
from smart_buildings.learning.cold_debt_preparation_policy import ColdDebtPreparationPolicy


class ColdDebtPreparationTests(unittest.TestCase):
    options=dict(setback_k=15.,cooling_setback_k=15.,comfort_margin=.1,pressure_frontier=False)

    def test_disabled_and_unknown_phase_match_joint_without_changing_night_floor(self):
        old=JointEnergyPolicy(_make_meta(),None,**self.options)
        disabled=ColdDebtPreparationPolicy(_make_meta(),None,cold_debt_preparation=False,**self.options)
        unknown=ColdDebtPreparationPolicy(_make_meta(),None,**self.options)
        for hour in [0.,1.,2.,3.,4.]:
            obs=clock(hour,temp=275.)
            actions=[p.get_action(obs) for p in (old,disabled,unknown)]
            for a in actions[1:]:
                for k in a:np.testing.assert_array_equal(a[k],actions[0][k])
        self.assertEqual(unknown.setback_k,15.);self.assertFalse(unknown.cold_debt_trajectories)

    def test_observed_cold_early_ramp_never_relaxes_parent_and_clears_at_opening(self):
        p=ColdDebtPreparationPolicy(_make_meta(),None,**self.options)
        p.opening_phase=6.
        for z in p.zones:p.observed_windows[True][z['vav_id']]=np.array([294.,297.])
        p.get_action(clock(3.,temp=280.))
        self.assertEqual(len(p.cold_debt_trajectories),2)
        z=p.zones[0];obs=clock(4.,temp=282.)
        p.preparing=True;p.remaining_hours=2.
        parent=JointEnergyPolicy._zone_sensor_band(p,obs,z,289.,298.)
        low,high=p._zone_sensor_band(obs,z,289.,298.)
        self.assertAlmostEqual(low+.1,280.+(294.1-280.)/3.)
        self.assertGreaterEqual(low,parent[0]);self.assertEqual(high,parent[1])
        p.get_action(clock(6.,temp=294.,comfort=1,soon=1))
        self.assertFalse(p.cold_debt_trajectories)
        p.reset();self.assertEqual(p.cold_debt_zone_calls,0)

    def test_mild_room_does_not_trigger(self):
        p=ColdDebtPreparationPolicy(_make_meta(),None,**self.options);p.opening_phase=6.
        for z in p.zones:p.observed_windows[True][z['vav_id']]=np.array([294.,297.])
        p.get_action(clock(3.,temp=292.))
        self.assertFalse(p.cold_debt_trajectories)


if __name__=='__main__':unittest.main()
