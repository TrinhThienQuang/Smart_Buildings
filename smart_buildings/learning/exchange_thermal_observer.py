"""Experimental causal observer, not yet selected as a control policy.

dT = a*dT_previous + b*dQ_kW + d*Q_kW + e*(outside-T_end) + c.
The implicit air-side and outside terms are solved before forecasting. Only
participant observations and actual previously sent commands are required.
"""
from __future__ import annotations

import numpy as np

from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy


class ExchangeThermalObserver(ThermalLoadPolicy):
    def reset(self):
        super().reset()
        n = sum(len(c['zones']) for c in self.ahu_controllers)
        self.model_parameters = np.tile([.55, .35, .01, .01, 0.], (n, 1))
        self.model_covariance = np.tile(np.diag([.1, 1., .01, .001, .002]), (n, 1, 1))
        self.current_observation = None

    def get_action(self, obs):
        raise NotImplementedError('Observer prototype: supply actual commands through history')

    def outside(self, obs):
        result = np.empty(len(self.zones))
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            result[inds] = float(obs[ctrl['oat_idx']])
        return result

    @staticmethod
    def transition(parameters, temperature, delta, previous_q, g, supply, coil, outside):
        a, b, d, e, c = parameters.T
        response = (b + d) / 1000.
        numerator = (temperature + a * delta - b * previous_q / 1000.
                     + response * (coil + g * supply) + e * outside + c)
        return numerator / (1. + response * g + e)

    def _update(self, temperature):
        delta = None if self.previous_temperature is None else temperature - self.previous_temperature
        observed_q = None
        if len(self.history) == 2:
            old_action, old_obs = self.history[0]
            g, ts, coil = self._physical(old_action, old_obs, self.previous_temperature)
            observed_q = coil + g * (ts - temperature)
            if self.previous_q is not None and self.previous_delta is not None:
                phi = np.column_stack((self.previous_delta, (observed_q - self.previous_q) / 1000.,
                                       observed_q / 1000., self.outside(old_obs) - temperature,
                                       np.ones(len(temperature))))
                pphi = np.einsum('nij,nj->ni', self.model_covariance, phi)
                gain = pphi / (.998 + np.einsum('ni,ni->n', phi, pphi))[:, None]
                residual = np.clip(delta - np.einsum('ni,ni->n', self.model_parameters, phi), -2., 2.)
                self.model_parameters += gain * residual[:, None]
                np.clip(self.model_parameters, [.05, .03, 0., 0., -.3], [.95, 3., .15, .15, .3], out=self.model_parameters)
                self.model_covariance = (self.model_covariance - np.einsum('ni,nj->nij', gain, pphi)) / .998
                self.model_updates += 1
        delta = np.zeros_like(temperature) if delta is None else delta
        if self.history and observed_q is not None:
            action, previous_obs = self.history[-1]
            g, ts, coil = self._physical(action, previous_obs, temperature)
            now = self.transition(self.model_parameters, temperature, delta, observed_q,
                                  g, ts, coil, self.outside(previous_obs))
            last_q = coil + g * (ts - now)
            current = self.current_observation if self.current_observation is not None else previous_obs
            zeros = np.zeros(len(temperature))
            free = self.transition(self.model_parameters, now, now - temperature, last_q,
                                   zeros, zeros, zeros, self.outside(current))
        else:
            now, free = temperature.copy(), temperature.copy()
        a, b, d, e, c = self.model_parameters.T
        # This effective coefficient makes the standard inverse allocator's
        # (free+B*(coil+g*Ts))/(1+B*g) exactly match the generalized model.
        self.theta = np.column_stack((a / (1. + e), (b + d) / (1. + e), c / (1. + e)))
        self.previous_delta = delta.copy()
        self.previous_q = None if observed_q is None else observed_q.copy()
        self.previous_temperature = temperature.copy()
        return now, np.clip(free, temperature - 10., temperature + 10.)
