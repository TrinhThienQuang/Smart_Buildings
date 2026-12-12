import unittest
from smart_buildings.learning.stored_cooling_policy import StoredCoolingPolicy
from test_adaptive_plant_policy import _make_meta
from test_ramped_thermal import clock


class StoredCoolingTests(unittest.TestCase):
    def make(self):
        return StoredCoolingPolicy(_make_meta(),None,setback_k=15,cooling_setback_k=15,comfort_margin=.1)

    def test_only_past_hot_swing_enables_storage_and_resets(self):
        p=self.make();p.outside_history.extend([299.,315.]*144);p.opening_phase=6.
        o=clock(3,temp=310);lo,hi,_,_=p._effective_schedule_band(o);p._zone_sensor_band(o,p.zones[0],lo,hi)
        self.assertAlmostEqual(p.storage_targets['VAV_1'],294.5)
        o=clock(4,temp=306);lo,hi,_,_=p._effective_schedule_band(o);zlo,zhi=p._zone_sensor_band(o,p.zones[0],lo,hi)
        self.assertLess(zhi-.1,306.);self.assertGreater(zhi-.1,294.5)
        p._effective_schedule_band(clock(6,comfort=1,soon=1,temp=295))
        self.assertEqual(p.storage_targets,{})
        p.reset();self.assertFalse(p.outside_history)

    def test_flat_weather_or_missing_history_does_not_enable_storage(self):
        for history in ([300.]*288,[]):
            p=self.make();p.opening_phase=6.;p.outside_history.extend(history)
            o=clock(3,temp=310);lo,hi,_,_=p._effective_schedule_band(o);p._zone_sensor_band(o,p.zones[0],lo,hi)
            self.assertFalse(p.storage_targets)


if __name__=='__main__':unittest.main()
