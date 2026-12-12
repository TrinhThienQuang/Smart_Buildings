import unittest
import numpy as np
from test_adaptive_plant_policy import _make_meta,_make_obs
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.late_warm_storage_policy import LateWarmStoragePolicy


class LateWarmStorageTests(unittest.TestCase):
    def test_disabled_and_unknown_closing_phase_match_baseline(self):
        base=AlignedBandPolicy(_make_meta(),None)
        disabled=LateWarmStoragePolicy(_make_meta(),None,late_storage=False)
        unknown=LateWarmStoragePolicy(_make_meta(),None)
        for t in range(40):
            obs=_make_obs(t1_k=292.+t*.02,t2_k=295.,oat_k=265.)
            actions=[p.get_action(obs) for p in (base,disabled,unknown)]
            for action in actions[1:]:
                for k in actions[0]:np.testing.assert_array_equal(action[k],actions[0][k])
        self.assertEqual(unknown.late_storage_zone_calls,0)

    def test_charge_uses_past_closing_and_warm_history_and_respects_upper_band(self):
        p=LateWarmStoragePolicy(_make_meta(),None,comfort_margin=.1)
        p.late_closing_phase=19.;p.late_outside.extend(np.linspace(260.,270.,288))
        obs=_make_obs(t1_k=294.,t2_k=294.,oat_k=270.)
        obs[p.hod_sin_idx],obs[p.hod_cos_idx]=np.sin(18.*np.pi/12),np.cos(18.*np.pi/12)
        captured=[];original=p._allocate
        def capture(ctrl,inds,now,free,lo,hi,tw,oat):
            captured.append((lo.copy(),hi.copy()));return original(ctrl,inds,now,free,lo,hi,tw,oat)
        p._allocate=capture;p.get_action(obs)
        self.assertTrue(p.late_storage_active)
        np.testing.assert_allclose(captured[0][0],295.1)
        np.testing.assert_allclose(captured[0][1],296.9)
        self.assertTrue(np.all(captured[0][0]<captured[0][1]))
        self.assertEqual(p.late_storage_zone_calls,2)
        p.reset();self.assertIsNone(p.late_closing_phase);self.assertEqual(len(p.late_outside),0)


if __name__=='__main__':unittest.main()
