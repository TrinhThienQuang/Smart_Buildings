"""Experimental two-stage cold storage for observed hot, swinging weather.

Learn the opening phase from comfort flags. After a complete day of hot
outside telemetry, cool vacant rooms during the early preparation window,
then recover their air temperature before opening. Consider outdoor-air
heating explicitly when it can replace reheat. No future weather or internal
mass temperatures are available to this controller.
"""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


class NightStoragePolicy(VacancyAwareThermalPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 night_storage=True, bank_hours=6., recovery_bank_hours=2.,
                 bank_depth_k=2., **options):
        self.night_storage = bool(night_storage)
        self.bank_hours = float(bank_hours)
        self.recovery_bank_hours = float(recovery_bank_hours)
        self.bank_depth_k = float(bank_depth_k)
        if not 1. <= self.recovery_bank_hours < self.bank_hours < 12.:
            raise ValueError('Invalid cold storage timing')
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.bank_active = False
        self.bank_initial = {}
        self.bank_recovery = {}

    def _effective_schedule_band(self, obs):
        outside = self.outside_history
        eligible = (self.night_storage and len(outside) == 288
                    and min(outside) > float(self.comfort_temp_window[0]) + 3.
                    and max(outside) > float(self.comfort_temp_window[1]) + 8.
                    and max(outside) - min(outside) > 6.)
        # Finish recovery even if a cold front changes eligibility after
        # charging has begun. Normal schedule exit clears the latch below.
        eligible = bool(eligible or (self.night_storage and (self.bank_initial or self.bank_recovery)))
        original = self.recovery_hours
        self.recovery_hours = self.bank_hours if eligible else original
        try:
            result = super()._effective_schedule_band(obs)
        finally:
            self.recovery_hours = original
        self.bank_active = bool(eligible and self.preparing)
        if not self.bank_active:
            self.bank_initial.clear()
            self.bank_recovery.clear()
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if not self.bank_active:
            return zlo, zhi
        key = zone['vav_id']
        current = float(obs[zone['temp_idx']]) * self._zone_std + self._zone_mean
        final = float(self.comfort_temp_window[0]) + self.comfort_margin
        if self.remaining_hours > self.recovery_bank_hours:
            target = float(self.comfort_temp_window[0]) - self.bank_depth_k
            if key not in self.bank_initial:
                self.bank_initial[key] = (max(current, target), self.remaining_hours)
            initial, duration = self.bank_initial[key]
            fraction = np.clip((self.remaining_hours - self.recovery_bank_hours)
                               / max(duration - self.recovery_bank_hours, 1e-6), 0., 1.)
            zhi = target + (initial - target) * fraction + .1
        else:
            if key not in self.bank_recovery:
                self.bank_recovery[key] = (min(current, final), max(self.remaining_hours, 1. / 12.))
            initial, duration = self.bank_recovery[key]
            target = final + (initial - final) * np.clip(self.remaining_hours / duration, 0., 1.)
            zlo = target - .1
            zhi = float(self.comfort_temp_window[1]) - self.comfort_margin + .1
        return zlo, zhi

    @staticmethod
    def _power(result, now, tw, oat):
        setpoint, pressure, recirc, damper, valve, _ = result
        flow = 2. * damper * np.sqrt(pressure / 2000.)
        mixed = recirc * np.dot(flow, now) / max(flow.sum(), 1e-8) + (1. - recirc) * oat
        supply = min(setpoint, mixed)
        fan = flow.sum() * pressure * (2. - recirc) / .9
        cooling = max(mixed - supply, 0.) * 1206. * flow.sum() / 3.
        heat = 125.4 * np.sqrt(20.) * max(tw - supply, 0.) * valve.sum()
        return fan + cooling, heat

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        base = super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if not self.night_storage or oat <= float(lower.max()) + .5 or not np.any(free < lower):
            return base
        # Pure outside air can warm the rooms without a reheat coil. Score
        # its fan and any cooling needed to respect the305K supply limit.
        supply = min(305., oat)
        b = self.theta[inds, 1] / 1000.
        wanted = np.maximum((lower - free) / b, 0.) / (1206. * np.maximum(supply - lower, .1))
        pressure = float(np.clip(2000. * (wanted.max(initial=0.) / 2.) ** 2, 200., 2000.))
        maximum = 2. * np.sqrt(pressure / 2000.)
        flow = np.clip(wanted, .1 * maximum, maximum)
        g = 1206. * flow
        prediction = (free + b * g * supply) / (1. + b * g)
        candidate = (305., pressure, 0., flow / maximum, np.zeros(len(inds)), prediction)
        electricity, heat = self._power(candidate, now, tw, oat)
        cost = self._cost(prediction, lower, upper, electricity, heat)
        if base is None:
            old_cost = self._cost(free, lower, upper)
        else:
            electricity, heat = self._power(base, now, tw, oat)
            old_cost = self._cost(base[5], lower, upper, electricity, heat)
        return candidate if cost < .99 * old_cost else base
