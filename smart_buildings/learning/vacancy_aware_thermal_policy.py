"""Relax scheduled comfort only after sustained observed whole-building vacancy.

The rule uses the participant's current occupant-count sensor. It neither
predicts holidays nor uses a scenario identifier or future occupancy. A grace
period preserves morning preparation and short zero-count observations.
"""
from __future__ import annotations

import numpy as np

from smart_buildings.learning.stored_cooling_policy import StoredCoolingPolicy


class VacancyAwareThermalPolicy(StoredCoolingPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 vacancy_grace_steps=12, **options):
        self.vacancy_grace_steps = int(vacancy_grace_steps)
        if self.vacancy_grace_steps < 1:
            raise ValueError('Vacancy grace must be positive')
        super().__init__(building_meta_data, action_spec, config, **options)
        self.occupancy_index = self._name_to_idx.get('num_occupants')
        normalization = building_meta_data['observation_normalization_metadata'].get('num_occupants', {})
        self.occupancy_mean = float(normalization.get('sample_mean', 0.))
        self.occupancy_std = float(normalization.get('sample_std', 1.))

    def reset(self):
        super().reset()
        self.empty_comfort_steps = 0
        self.observed_vacant = False

    def get_action(self, obs):
        occupied_schedule = bool(obs[self.comfort_now_idx] > .5)
        if self.occupancy_index is not None:
            count = float(obs[self.occupancy_index]) * self.occupancy_std + self.occupancy_mean
            empty = abs(count) < 1e-8
        else:
            empty = False
        if occupied_schedule and empty:
            self.empty_comfort_steps += 1
        else:
            self.empty_comfort_steps = 0
        self.observed_vacant = self.empty_comfort_steps >= self.vacancy_grace_steps
        return super().get_action(obs)

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        if self.observed_vacant:
            self.preparing = False
            self.zone_recovery.clear()
            self.storage_targets.clear()
            return float(self.eco_temp_window[0]), float(self.eco_temp_window[1]), False, False
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        if not self.observed_vacant:
            return super()._zone_sensor_band(obs, zone, lo, hi)
        # Preserve each zone's offset from the scheduled comfort band while
        # selecting the already tested unoccupied operating band. The raw
        # observation and the observer's action history remain unchanged.
        offsets = []
        for key, reference in [('lo_idx', self.comfort_temp_window[0]),
                               ('hi_idx', self.comfort_temp_window[1])]:
            index = zone[key]
            value = float(obs[index]) if index is not None else float(reference)
            offsets.append(value - float(reference))
        return (float(self.eco_temp_window[0]) + offsets[0] - self.setback_k,
                float(self.eco_temp_window[1]) + offsets[1] + self.cooling_setback_k)
