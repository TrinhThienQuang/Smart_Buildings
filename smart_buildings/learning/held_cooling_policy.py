"""Hold causally initiated comfort-band cooling storage after opening.

Keep existing stored-cooling targets for a fixed occupied holding interval,
then return to the ordinary comfort upper bound. No new charging is initiated
from a scenario ID, weather file or forecast. This is experimental.
"""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


class HeldCoolingPolicy(AlignedBandPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *, hold_cooling_hours=2., **options):
        self.hold_cooling_hours = float(hold_cooling_hours)
        if self.hold_cooling_hours < 0.:
            raise ValueError('Holding interval cannot be negative')
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.held_cooling_targets = {}
        self.held_cooling_zone_calls = 0

    def _effective_schedule_band(self, obs):
        comfortable = bool(obs[self.comfort_now_idx] > .5)
        if self.hold_cooling_hours > 0. and comfortable and self.preparing and self.storage_targets:
            self.held_cooling_targets = self.storage_targets.copy()
        result = super()._effective_schedule_band(obs)
        hour = float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx])%(2*np.pi))*24/(2*np.pi)
        elapsed = None if self.opening_phase is None else (hour-self.opening_phase)%24
        if (not comfortable or self.observed_vacant or self.hold_cooling_hours == 0.
                or elapsed is None or elapsed >= self.hold_cooling_hours-1e-5):
            self.held_cooling_targets.clear()
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        target = self.held_cooling_targets.get(zone['vav_id'])
        if target is not None and bool(obs[self.comfort_now_idx] > .5) and not self.observed_vacant:
            # Parent adds/subtracts0.25K in occupied mode. Keep the effective
            # holding target inside each corrected per-zone comfort window.
            lower, upper = zlo+.25, zhi-.25
            if upper-lower > .2:
                effective = max(lower+.2, min(float(target), upper))
                zhi = min(zhi, effective+.25)
                self.held_cooling_zone_calls += 1
        return zlo, zhi
