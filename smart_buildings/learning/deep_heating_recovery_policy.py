"""Test a colder vacant band with gradual, causal morning heating recovery.

Before the opening phase has been observed, retain v22's15K heating setback.
Once learned, the existing recovery window can prepare cold rooms gradually.
No future weather or occupancy, dates, or scenario identity are used.
"""
from __future__ import annotations

import numpy as np

from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


class DeepHeatingRecoveryPolicy(VacancyAwareThermalPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 setback_k=30., heating_recovery=True, heating_recovery_gap_k=4.,
                 startup_setback_k=15., **options):
        self.heating_recovery = bool(heating_recovery)
        self.heating_recovery_gap_k = float(heating_recovery_gap_k)
        self.startup_setback_k = float(startup_setback_k)
        super().__init__(building_meta_data, action_spec, config, setback_k=setback_k, **options)

    def reset(self):
        super().reset()
        self.heating_trajectories = {}

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        if not self.preparing:
            self.heating_trajectories.clear()
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if not self.heating_recovery:
            return zlo, zhi
        if self.opening_phase is None and not bool(obs[self.comfort_now_idx] > .5) and not bool(obs[self.comfort_soon_idx] > .5):
            # Do not cool the first unknown night more than v22: the first
            # authoritative warning gives only one hour to recover.
            zlo += max(0., self.setback_k - self.startup_setback_k)
        if not self.preparing:
            return zlo, zhi
        key = zone['vav_id']
        final = float(self.comfort_temp_window[0]) + self.comfort_margin
        if key not in self.heating_trajectories and self.remaining_hours > 1. + 1e-5:
            current = float(obs[zone['temp_idx']]) * self._zone_std + self._zone_mean
            if current < final - self.heating_recovery_gap_k:
                self.heating_trajectories[key] = (current, self.remaining_hours)
        if key in self.heating_trajectories:
            initial, duration = self.heating_trajectories[key]
            fraction = float(np.clip(self.remaining_hours / duration, 0., 1.))
            target = final + (initial - final) * fraction
            zlo = target - .1  # ThermalLoadPolicy adds its unoccupied margin.
        return zlo, zhi
