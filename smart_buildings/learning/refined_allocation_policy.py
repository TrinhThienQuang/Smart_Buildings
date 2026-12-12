"""Refine our inverse allocator's supply-temperature candidates and cooling cost.

The legacy six candidates remain in every search. Additional candidates are
intermediate temperatures and physical knees at the minimum fan pressure.
Only participant observations and our online ARX state enter this controller.
"""
from __future__ import annotations

import numpy as np

from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


class RefinedAllocationPolicy(VacancyAwareThermalPolicy):
    LEGACY_SETPOINTS = np.array([285., 288., 291., 294., 297., 305.])

    def __init__(self, building_meta_data, action_spec, config=None, *,
                 supply_step_k=1., cooling_cop=3.5, analytic_knees=True, **options):
        self.supply_step_k = None if supply_step_k is None else float(supply_step_k)
        if self.supply_step_k is not None and not .25 <= self.supply_step_k <= 5.:
            raise ValueError('Supply step must be between0.25 and5K')
        self.cooling_cop = float(cooling_cop)
        if self.cooling_cop <= 0.:
            raise ValueError('Cooling COP must be positive')
        self.analytic_knees = bool(analytic_knees)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.allocation_evaluations = 0
        self.nonlegacy_choices = 0

    def _setpoints(self, b, free, lower, upper):
        parts = [self.LEGACY_SETPOINTS]
        if self.supply_step_k is not None:
            parts.append(np.arange(285., 305., self.supply_step_k))
        if self.analytic_knees:
            minimum_pressure_max_flow = 2. * np.sqrt(.1)
            floor_flow = .1 * minimum_pressure_max_flow
            # At maximum damper and200Pa, this temperature just supplies
            # the cooling a zone needs. At minimum damper, the second knee
            # is where an otherwise unnecessary reheat coil first turns on.
            parts.append(upper + (upper - free) / (b * 1206. * minimum_pressure_max_flow))
            parts.append(lower + (lower - free) / (b * 1206. * floor_flow))
        return np.unique(np.clip(np.concatenate(parts), 285., 305.))

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        if self.supply_step_k is None and not self.analytic_knees and self.cooling_cop == 3.:
            return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if self.heat_charge_k > 0 and oat < float(now.mean()) - 5. and np.any(free < lower):
            lower = np.minimum(lower + self.heat_charge_k, upper - .1)
        b = self.theta[inds, 1] / 1000.
        request = (np.clip(free, lower, upper) - free) / b
        setpoints = self._setpoints(b, free, lower, upper)
        count = len(setpoints)
        flow = np.full((count, len(inds)), .0632455532)
        recirc = np.full(count, .7)
        heat_gap = max(.5, min(tw, 308.15) - float(np.max(lower)))
        for _ in range(2):
            # Keep the legacy row-wise reduction order; changing the search
            # must not also change the identified thermal model numerically.
            ret = np.array([float(np.dot(row, now) / max(row.sum(), 1e-8)) for row in flow])
            mixed = recirc * ret + (1. - recirc) * oat
            ts = np.minimum(setpoints, mixed)
            mask = (oat < ret) & (oat <= setpoints) & (setpoints < .7 * ret + .3 * oat)
            if np.any(mask):
                recirc[mask] = np.clip((setpoints[mask] - oat) / (ret[mask] - oat), 0., .7)
                mixed[mask] = recirc[mask] * ret[mask] + (1. - recirc[mask]) * oat
                ts[mask] = np.minimum(setpoints[mask], mixed[mask])
            heat_flow = np.maximum(request, 0.) / (1206. * heat_gap)
            water_max = 125.4 * np.sqrt(20.) * np.maximum(tw - ts, 0.)
            peak_flow = water_max / (1206. * np.maximum(min(tw, 308.15) - ts, .1))
            heat_flow = np.minimum(heat_flow[None, :], peak_flow[:, None])
            cool_flow = np.maximum(-request, 0.)[None, :] / (1206. * np.maximum(upper[None, :] - ts[:, None], .1))
            wanted = np.maximum(heat_flow, cool_flow)
            pressure = np.array([float(np.clip(2000. * (row.max(initial=0.) / 2.) ** 2, 200., 2000.)) for row in wanted])
            maximum = 2. * np.sqrt(pressure / 2000.)
            flow = np.clip(wanted, .1 * maximum[:, None], maximum[:, None])
        g = 1206. * flow
        coil = np.maximum((lower - free)[None, :] / b[None, :] + g * (lower[None, :] - ts[:, None]), 0.)
        coil_cap = np.minimum(125.4 * np.sqrt(20.) * np.maximum(tw - ts, 0.)[:, None],
                              g * np.maximum(min(tw, 308.15) - ts, 0.)[:, None])
        coil = np.minimum(coil, coil_cap)
        pred = (free[None, :] + b[None, :] * (coil + g * ts[:, None])) / (1. + b[None, :] * g)
        fan = flow.sum(axis=1) * pressure * (2. - recirc) / .9
        cooling = np.maximum(mixed - ts, 0.) * g.sum(axis=1) / self.cooling_cop
        deviation = np.maximum(lower[None, :] - pred, 0.) + np.maximum(pred - upper[None, :], 0.)
        costs = ((deviation + np.maximum(deviation - 5., 0.) ** 2 / 5.).sum(axis=1)
                 + (fan + cooling) / 6000. + coil.sum(axis=1) / 10000.)
        choice = int(np.argmin(np.r_[self._cost(free, lower, upper), costs])) - 1
        self.allocation_evaluations += 1
        if choice < 0:
            return None
        if not np.any(self.LEGACY_SETPOINTS == setpoints[choice]):
            self.nonlegacy_choices += 1
        valve = coil[choice] / max(125.4 * np.sqrt(20.) * max(tw - ts[choice], 0.), 1e-8)
        return (float(setpoints[choice]), float(pressure[choice]), float(recirc[choice]),
                flow[choice] / maximum[choice], valve, pred[choice])
