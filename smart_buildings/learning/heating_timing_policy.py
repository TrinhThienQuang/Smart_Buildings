"""Fixed causal alternatives to the original full-target heating preparation.

Keep cooling recovery, vacancy, night floors, identification and every comfort
window unchanged. Only after observing the schedule phase, compare a fixed
half-hour full-target start or a one-hour heating ramp. No thermal planner,
future observations, scenario lookup, or simulator state enters this policy.
"""
from __future__ import annotations

import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


class HeatingTimingPolicy(AlignedBandPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 heating_timing='baseline', **options):
        if heating_timing not in ('baseline', 'late_half_hour', 'ramp_one_hour'):
            raise ValueError('Unknown fixed heating timing')
        self.heating_timing = heating_timing
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.heating_timing_origins = {}
        self.heating_timing_zone_calls = 0
        self.heating_timing_days = set()
        self.heating_timing_calls = 0

    def get_action(self, obs):
        self.heating_timing_calls += 1
        return super().get_action(obs)

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        if (not self.preparing or self.remaining_hours > 1.+1e-5
                or bool(obs[self.comfort_now_idx] > .5)):
            self.heating_timing_origins.clear()
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if (self.heating_timing == 'baseline' or not self.preparing
                or self.opening_phase is None or self.observed_vacant
                or bool(obs[self.comfort_now_idx] > .5)
                or not bool(obs[self.comfort_soon_idx] > .5)):
            return zlo, zhi
        key = zone['vav_id']
        final_window = self.observed_windows[True].get(key)
        eco_window = self.observed_windows[False].get(key)
        if final_window is None:
            # Zone offsets may be observed first in the off-hour band.
            offset = 0. if eco_window is None else float(eco_window[0])-float(self.eco_temp_window[0])
            final_lower = float(self.comfort_temp_window[0])+offset
        else:
            final_lower = float(final_window[0])
        eco_lower = (float(eco_window[0]) if eco_window is not None
                     else float(self.eco_temp_window[0])+final_lower-float(self.comfort_temp_window[0]))
        floor = eco_lower-self.setback_k
        # End at exactly the unchanged allocator's requested heating target.
        # Its preparation clamp can differ from the occupied per-zone band;
        # changing that clamp would confound this timing experiment.
        final = zlo+.1
        if self.heating_timing == 'late_half_hour':
            if self.remaining_hours <= .5+1e-5:
                return zlo, zhi
            new_lower = floor
        else:
            if key not in self.heating_timing_origins:
                current = float(obs[zone['temp_idx']])*self._zone_std+self._zone_mean
                self.heating_timing_origins[key] = (min(current, final), max(self.remaining_hours, 1./12.))
            initial, duration = self.heating_timing_origins[key]
            target = final+(initial-final)*float(np.clip(self.remaining_hours/duration, 0., 1.))
            new_lower = max(floor, target-.1)
        if new_lower < zlo-1e-8:
            self.heating_timing_zone_calls += 1
            self.heating_timing_days.add((self.heating_timing_calls-1)//288)
        return min(zlo, new_lower), zhi
