"""Compare lower fan-pressure allocations with the unchanged aligned action.

The original allocator meets the largest flow request and clips every other
zone to that pressure's damper floor. Lower pressure may reduce both fan work
and forced outdoor-air conditioning, at the price of a constrained peak zone.
Evaluate that tradeoff with the existing one-step model; never change bands,
the model fit, or observations. Only participant equipment equations are used.
"""
from __future__ import annotations

import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


class PressureFrontierPolicy(AlignedBandPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 pressure_frontier=True, **options):
        self.pressure_frontier = bool(pressure_frontier)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.pressure_frontier_choices = 0
        self.pressure_frontier_evaluations = 0
        self.pressure_frontier_proxy_gain = 0.

    def _physical_solution(self, solution, b, now, free, lower, upper, tw, oat):
        if solution is None:
            return self._cost(free, lower, upper), free
        setpoint, pressure, recirc, dampers, valves, _ = solution
        flow = 2. * np.sqrt(pressure / 2000.) * dampers
        if flow.sum() > 20.:
            flow = flow * (20. / flow.sum())
        ret = float(np.dot(flow, now) / max(flow.sum(), 1e-8))
        mixed = recirc * ret + (1. - recirc) * oat
        ts = min(setpoint, mixed)
        g = 1206. * flow
        coil = np.minimum(125.4 * np.sqrt(20.) * max(tw-ts, 0.) * valves,
                          g * max(min(tw, 308.15)-ts, 0.))
        pred = (free + b * (coil + g * ts)) / (1. + b * g)
        fan = flow.sum() * pressure * (2. - recirc) / .9
        # Keep the baseline's COP3 proxy. This experiment changes pressure,
        # not cooling-cost weights; actual reward is tested independently.
        cooling = max(mixed-ts, 0.) * g.sum() / 3.
        return self._cost(pred, lower, upper, fan+cooling, coil.sum()), pred

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        baseline = super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if not self.pressure_frontier:
            return baseline
        b = self.theta[inds, 1] / 1000.
        request = (np.clip(free, lower, upper) - free) / b
        setpoints = np.array([285., 288., 291., 294., 297., 305.])
        flow = np.full((6, len(inds)), .0632455532)
        recirc = np.full(6, .7)
        heat_gap = max(.5, min(tw, 308.15)-float(np.max(lower)))
        for _ in range(2):
            ret = np.array([float(np.dot(row, now) / max(row.sum(), 1e-8)) for row in flow])
            mixed = recirc * ret + (1. - recirc) * oat
            ts = np.minimum(setpoints, mixed)
            mask = (oat < ret) & (oat <= setpoints) & (setpoints < .7 * ret + .3 * oat)
            recirc[mask] = np.clip((setpoints[mask]-oat)/(ret[mask]-oat), 0., .7)
            mixed[mask] = recirc[mask]*ret[mask] + (1.-recirc[mask])*oat
            ts[mask] = np.minimum(setpoints[mask], mixed[mask])
            heat_flow = np.maximum(request, 0.) / (1206. * heat_gap)
            water_max = 125.4 * np.sqrt(20.) * np.maximum(tw-ts, 0.)
            peak_flow = water_max / (1206. * np.maximum(min(tw, 308.15)-ts, .1))
            wanted = np.maximum(np.minimum(heat_flow[None, :], peak_flow[:, None]),
                                np.maximum(-request, 0.)[None, :] /
                                (1206. * np.maximum(upper[None, :]-ts[:, None], .1)))
            pressure = np.clip(2000. * (wanted.max(axis=1)/2.)**2, 200., 2000.)
            maximum = 2. * np.sqrt(pressure/2000.)
            flow = np.clip(wanted, .1*maximum[:, None], maximum[:, None])
        baseline_cost, _ = self._physical_solution(baseline, b, now, free, lower, upper, tw, oat)
        best_cost, best = baseline_cost, baseline
        for j in np.flatnonzero(pressure > 210.):
            # Fixed grid, declared before replay/closed-loop evaluation.
            # Include200Pa and two intermediate maximum-flow fractions.
            candidates = np.unique(np.clip(pressure[j]*np.array([0., .25, .5625]), 200., pressure[j]))
            for p in candidates:
                max_flow = 2. * np.sqrt(p/2000.)
                f = np.clip(wanted[j], .1*max_flow, max_flow)
                if f.sum() > 20.:
                    f *= 20./f.sum()
                ret = float(np.dot(f, now)/max(f.sum(), 1e-8))
                r = .7
                if oat < ret and oat <= setpoints[j] < .7*ret+.3*oat:
                    r = float(np.clip((setpoints[j]-oat)/(ret-oat), 0., .7))
                supply = min(setpoints[j], r*ret+(1.-r)*oat)
                g = 1206.*f
                coil = np.maximum((lower-free)/b + g*(lower-supply), 0.)
                coil = np.minimum(coil, np.minimum(125.4*np.sqrt(20.)*max(tw-supply, 0.),
                                                   g*max(min(tw, 308.15)-supply, 0.)))
                valves = coil/max(125.4*np.sqrt(20.)*max(tw-supply, 0.), 1e-8)
                solution = (float(setpoints[j]), float(p), r, f/max_flow, valves, free)
                cost, pred = self._physical_solution(solution, b, now, free, lower, upper, tw, oat)
                self.pressure_frontier_evaluations += 1
                if cost < best_cost-1e-10:
                    best_cost = cost
                    best = (*solution[:5], pred)
        if best is not baseline:
            self.pressure_frontier_choices += 1
            self.pressure_frontier_proxy_gain += baseline_cost-best_cost
        return best
