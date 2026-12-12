"""Early cold charging inside the comfort band, with limited fan pressure.

Only observed hot nights with a substantial daily swing qualify. Charge near
the comfort lower bound, reject early commands that would overcool any room,
and avoid inefficient cooling with excessive outside-air load. The final
authoritative preparation hour retains the ordinary allocator.
"""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


class ComfortStoragePolicy(VacancyAwareThermalPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 comfort_storage=True, charge_hours=4., charge_margin_k=.3,
                 minimum_margin_k=.1, maximum_heat_amplification=1.35, **options):
        self.comfort_storage = bool(comfort_storage)
        self.charge_hours = float(charge_hours)
        self.charge_margin_k = float(charge_margin_k)
        self.minimum_margin_k = float(minimum_margin_k)
        self.maximum_heat_amplification = float(maximum_heat_amplification)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.charging = False

    def _effective_schedule_band(self, obs):
        history = self.outside_history
        eligible = (self.comfort_storage and len(history) == 288
                    and min(history) > float(self.comfort_temp_window[0]) + 3.
                    and max(history) > float(self.comfort_temp_window[1]) + 8.
                    and max(history) - min(history) > 6.)
        original = self.recovery_hours
        self.recovery_hours = self.charge_hours if eligible else original
        try:
            result = super()._effective_schedule_band(obs)
        finally:
            self.recovery_hours = original
        self.charging = bool(eligible and self.preparing)
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        result = super()._zone_sensor_band(obs, zone, lo, hi)
        if not self.charging:
            return result
        # Current zone sensors carry the unoccupied setpoints before opening.
        # Preserve the zone's offset from the global unoccupied lower bound.
        index = zone['lo_idx']
        offset = (float(obs[index]) - float(self.eco_temp_window[0])) if index is not None else 0.
        floor = float(self.comfort_temp_window[0]) + offset
        return floor + self.minimum_margin_k - .1, floor + self.charge_margin_k + .1

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        if not self.charging or self.remaining_hours <= 1. + 1e-5:
            return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        b = self.theta[inds, 1] / 1000.
        setpoints = np.array([285., 288., 291., 294., 297., 305.])
        maximum = 2. * np.sqrt(200. / 2000.)
        flow = np.full((6, len(inds)), .1 * maximum)
        recirc = np.full(6, .7)
        for _ in range(2):
            ret = np.array([float(np.dot(row, now) / max(row.sum(), 1e-8)) for row in flow])
            mixed = recirc * ret + (1. - recirc) * oat
            mask = (oat < ret) & (oat <= setpoints) & (setpoints < .7 * ret + .3 * oat)
            recirc[mask] = np.clip((setpoints[mask] - oat) / (ret[mask] - oat), 0., .7)
            mixed = recirc * ret + (1. - recirc) * oat
            supply = np.minimum(setpoints, mixed)
            wanted = np.maximum(free - upper, 0.)[None, :] / (b[None, :] * 1206. * np.maximum(upper[None, :] - supply[:, None], .1))
            flow = np.clip(wanted, .1 * maximum, maximum)
        g = 1206. * flow
        prediction = (free[None, :] + b[None, :] * g * supply[:, None]) / (1. + b[None, :] * g)
        fan = flow.sum(axis=1) * 200. * (2. - recirc) / .9
        cooling = np.maximum(mixed - supply, 0.) * g.sum(axis=1)
        net_cooling = np.sum(g * (prediction - supply[:, None]), axis=1)
        feasible = (prediction >= lower[None, :] - 1e-6).all(axis=1)
        feasible &= cooling <= self.maximum_heat_amplification * np.maximum(net_cooling, 1e-8)
        costs = np.array([self._cost(pred, lower, upper, elec, 0.)
                          for pred, elec in zip(prediction, fan + cooling / 3.)])
        costs[~feasible] = np.inf
        choice = int(np.argmin(np.r_[self._cost(free, lower, upper), costs])) - 1
        if choice < 0:
            return None
        return (float(setpoints[choice]), 200., float(recirc[choice]),
                flow[choice] / maximum, np.zeros(len(inds)), prediction[choice])
