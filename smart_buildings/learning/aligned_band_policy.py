"""Reconcile delayed zone setpoint sensors at an observed schedule transition.

Trust current zone windows in steady periods. Only on a change of the
participant comfort flag, if a sensor still exactly matches its previously
observed mode, use the other mode's learned window (or metadata plus learned
zone offsets). Raw observations and identification history remain untouched.
"""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


class AlignedBandPolicy(VacancyAwareThermalPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *, align_bands=True, **options):
        self.align_bands = bool(align_bands)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.previous_comfort_flag = None
        self.band_transition = None
        self.observed_windows = {False: {}, True: {}}
        self.band_corrections = 0

    def get_action(self, obs):
        current = bool(obs[self.comfort_now_idx] > .5)
        self.band_transition = current if (self.previous_comfort_flag is not None
                                           and current != self.previous_comfort_flag) else None
        if current == self.previous_comfort_flag:
            for zone in self.zones:
                if zone['lo_idx'] is None or zone['hi_idx'] is None:
                    continue
                window = np.array([obs[zone['lo_idx']], obs[zone['hi_idx']]], dtype=float)
                if np.isfinite(window).all() and window[1] > window[0]:
                    self.observed_windows[current][zone['vav_id']] = window
        action = super().get_action(obs)
        self.previous_comfort_flag = current
        return action

    def _zone_sensor_band(self, obs, zone, lo, hi):
        current = self.band_transition
        if (not self.align_bands or current is None
            or zone['lo_idx'] is None or zone['hi_idx'] is None):
            return super()._zone_sensor_band(obs, zone, lo, hi)
        previous_window = self.observed_windows[not current].get(zone['vav_id'])
        raw = np.array([obs[zone['lo_idx']], obs[zone['hi_idx']]], dtype=float)
        if previous_window is None or not np.allclose(raw, previous_window, atol=1e-5, rtol=0.):
            return super()._zone_sensor_band(obs, zone, lo, hi)
        target = self.observed_windows[current].get(zone['vav_id'])
        if target is None:
            previous_global = self.eco_temp_window if current else self.comfort_temp_window
            target_global = self.comfort_temp_window if current else self.eco_temp_window
            target = np.asarray(target_global, dtype=float) + previous_window - np.asarray(previous_global)
        if target[1] <= target[0]:
            return super()._zone_sensor_band(obs, zone, lo, hi)
        local = np.asarray(obs, dtype=float).copy()
        local[zone['lo_idx']], local[zone['hi_idx']] = target
        self.band_corrections += 1
        return super()._zone_sensor_band(local, zone, lo, hi)
