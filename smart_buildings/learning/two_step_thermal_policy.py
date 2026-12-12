"""Consider heating now followed by an unpowered interval.

Both temperatures are predicted from our existing causal difference ARX.
Use the pulse only if it keeps both predictions inside the original band
and its average two-step cost beats steady operation. The next call still
recomputes its action from the new observation; no off command is forced.
"""
from __future__ import annotations

import numpy as np

from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


class TwoStepThermalPolicy(VacancyAwareThermalPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 two_step_min_gain=.05, **options):
        self.two_step_min_gain = float(two_step_min_gain)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.two_step_attempts = 0
        self.two_step_selected = 0

    @staticmethod
    def _power(result, now, tw, oat):
        setpoint, pressure, recirc, damper, valve, _ = result
        flow = 2. * damper * np.sqrt(pressure / 2000.)
        mixed = recirc * np.dot(flow, now) / max(flow.sum(), 1e-8) + (1. - recirc) * oat
        supply = min(setpoint, mixed)
        electricity = flow.sum() * pressure * (2. - recirc) / .9
        electricity += max(mixed - supply, 0.) * 1206. * flow.sum() / 3.
        heat = 125.4 * np.sqrt(20.) * max(tw - supply, 0.) * valve.sum()
        return electricity, heat

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        base = super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if base is None or oat >= float(lower.min()) - 5. or not np.any(base[4] > 0.):
            return base
        a = self.theta[inds, 0]
        c = self.theta[inds, 2]
        base_second = free + a * (base[5] - now) + c
        if np.all(base_second >= lower - .02) and np.all(base_second <= upper + .02):
            return base
        # T1 = free + b*Q1. With Q2=0, the difference model gives
        # T2 = T1 + a*(T1-now) - b*Q1 + c = free+a*(T1-now)+c.
        target = np.maximum(lower, now + (lower - free - c) / a)
        if np.any(target > upper - .02):
            return base
        self.two_step_attempts += 1
        pulse = super()._allocate(ctrl, inds, now, free, target, upper, tw, oat)
        if pulse is None:
            return base
        first = pulse[5]
        second = free + a * (first - now) + c
        if np.any(np.minimum(first, second) < lower - .02) or np.any(np.maximum(first, second) > upper + .02):
            return base
        base_electricity, base_heat = self._power(base, now, tw, oat)
        pulse_electricity, pulse_heat = self._power(pulse, now, tw, oat)
        base_cost = self._cost(base[5], lower, upper, base_electricity, base_heat)
        pulse_cost = .5 * (self._cost(first, lower, upper, pulse_electricity, pulse_heat)
                           + self._cost(second, lower, upper))
        if pulse_cost < base_cost * (1. - self.two_step_min_gain):
            self.two_step_selected += 1
            return pulse
        return base
