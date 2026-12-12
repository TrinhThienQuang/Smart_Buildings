"""Recover early only in AHUs that observed material overnight cooling debt.

Permit a deeper vacant heating floor after the opening phase is learned.
An AHU receives gradual early heating only when one of its rooms was observed
at least1K below the old vacant floor. Mild nights retain ordinary preparation.
"""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


class TriggeredHeatingRecoveryPolicy(AlignedBandPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 setback_k=30., startup_setback_k=15., debt_threshold_k=1.,
                 heating_recovery_gap_k=4., trigger_heating=True, **options):
        self.startup_setback_k = float(startup_setback_k)
        self.debt_threshold_k = float(debt_threshold_k)
        self.heating_recovery_gap_k = float(heating_recovery_gap_k)
        self.trigger_heating = bool(trigger_heating)
        super().__init__(building_meta_data, action_spec, config, setback_k=setback_k, **options)
        self.zone_position = {z['vav_id']: i for i, z in enumerate(self.zones)}

    def reset(self):
        super().reset()
        self.night_debt = self.recovery_enabled = None
        self.heating_trajectories = {}
        self.heating_trigger_zone_calls = 0

    def get_action(self, obs):
        if self.night_debt is None:
            self.night_debt = np.zeros(len(self.zones), dtype=bool)
            self.recovery_enabled = np.zeros(len(self.zones), dtype=bool)
        comfort = bool(obs[self.comfort_now_idx] > .5)
        soon = bool(obs[self.comfort_soon_idx] > .5)
        if comfort:
            self.night_debt[:] = False
        elif self.opening_phase is not None and not soon:
            temperature = np.asarray(obs)[self.t_indices]*self._zone_std+self._zone_mean
            old_floors = np.array([
                self.observed_windows[False].get(z['vav_id'], self.eco_temp_window)[0]
                - self.startup_setback_k + .1 for z in self.zones])
            self.night_debt |= temperature < old_floors-self.debt_threshold_k
        for indices in self.groups:
            self.recovery_enabled[indices] = self.trigger_heating and bool(self.night_debt[indices].any())
        return super().get_action(obs)

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        if not self.preparing:
            self.heating_trajectories.clear()
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        comfort, soon = bool(obs[self.comfort_now_idx] > .5), bool(obs[self.comfort_soon_idx] > .5)
        if self.opening_phase is None and not comfort and not soon:
            zlo += max(0., self.setback_k-self.startup_setback_k)
        if (not self.preparing or self.observed_vacant or self.recovery_enabled is None
                or not self.recovery_enabled[self.zone_position[zone['vav_id']]]):
            return zlo, zhi
        key = zone['vav_id']
        window = self.observed_windows[True].get(key, self.comfort_temp_window)
        final = float(window[0])+self.comfort_margin
        if key not in self.heating_trajectories and self.remaining_hours > 1.+1e-5:
            current = float(obs[zone['temp_idx']])*self._zone_std+self._zone_mean
            if current < final-self.heating_recovery_gap_k:
                self.heating_trajectories[key] = (current, self.remaining_hours)
        if key in self.heating_trajectories:
            initial, duration = self.heating_trajectories[key]
            fraction = float(np.clip(self.remaining_hours/duration, 0., 1.))
            zlo = final+(initial-final)*fraction-.1
            self.heating_trigger_zone_calls += 1
        return zlo, zhi
