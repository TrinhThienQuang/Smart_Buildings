"""Causal grey-box observer with a latent fabric temperature.

Air changes depend on outside exchange, fabric exchange, HVAC heat and
scheduled/occupant gains. The latent fabric follows measured room air with
a fixed four-hour coupling prior; no simulator fabric state is accessible.
This module is an observer prototype and cannot submit control actions.
"""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy


class MassThermalObserver(ThermalLoadPolicy):
    mass_rate = 1. / 48.

    def reset(self):
        super().reset()
        n = sum(len(c['zones']) for c in self.ahu_controllers)
        self.mass_parameters = np.tile([.02, .3, .35, .3, .1, .01], (n, 1))
        self.mass_covariance = np.tile(np.diag([.001, .03, .5, .03, .01, .001]), (n, 1, 1))
        self.mass_temperature = None
        self.forecast_mass = None
        self.current_observation = None

    def get_action(self, obs):
        raise NotImplementedError('Observer prototype; actual commands must be supplied through history')

    def outside(self, obs):
        result = np.empty(len(self.zones))
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            result[inds] = float(obs[ctrl['oat_idx']])
        return result

    def forcing_gains(self, obs):
        occupied = float(obs[self.comfort_now_idx] > .5)
        index = self._name_to_idx.get('num_occupants')
        people = max(0., float(obs[index])) if index is not None else 0.
        return occupied, people

    @staticmethod
    def transition(parameters, temperature, mass, g, supply, coil, outside, schedule, people):
        ae, am, b, gs, gp, drift = parameters.T
        return (temperature + ae * outside + am * mass
                + b * (coil + g * supply) / 1000. + gs * schedule + gp * people + drift) / (1. + ae + am + b * g / 1000.)

    def _update(self, temperature):
        if self.mass_temperature is None:
            self.mass_temperature = temperature.copy()
        observed_q = None
        if len(self.history) == 2:
            command, old_obs = self.history[0]
            g, supply, coil = self._physical(command, old_obs, self.previous_temperature)
            observed_q = coil + g * (supply - temperature)
            schedule, people = self.forcing_gains(old_obs)
            phi = np.column_stack((self.outside(old_obs) - temperature,
                                   self.mass_temperature - temperature, observed_q / 1000.,
                                   np.full(len(temperature), schedule), np.full(len(temperature), people),
                                   np.ones(len(temperature))))
            delta = temperature - self.previous_temperature
            pphi = np.einsum('nij,nj->ni', self.mass_covariance, phi)
            gain = pphi / (.998 + np.einsum('ni,ni->n', phi, pphi))[:, None]
            residual = np.clip(delta - np.einsum('ni,ni->n', self.mass_parameters, phi), -2., 2.)
            self.mass_parameters += gain * residual[:, None]
            np.clip(self.mass_parameters, [0., 0., .03, 0., 0., -.5],
                    [.5, 3., 3., 5., 3., .5], out=self.mass_parameters)
            self.mass_covariance = (self.mass_covariance - np.einsum('ni,nj->nij', gain, pphi)) / .998
            self.model_updates += 1
        if self.previous_temperature is not None:
            self.mass_temperature += self.mass_rate * (temperature - self.mass_temperature)
        if self.history and observed_q is not None:
            command, previous_obs = self.history[-1]
            g, supply, coil = self._physical(command, previous_obs, temperature)
            schedule, people = self.forcing_gains(previous_obs)
            now = self.transition(self.mass_parameters, temperature, self.mass_temperature,
                                  g, supply, coil, self.outside(previous_obs), schedule, people)
            self.forecast_mass = self.mass_temperature + self.mass_rate * (now - self.mass_temperature)
            current = self.current_observation if self.current_observation is not None else previous_obs
            schedule, people = self.forcing_gains(current)
            zero = np.zeros(len(temperature))
            free = self.transition(self.mass_parameters, now, self.forecast_mass,
                                   zero, zero, zero, self.outside(current), schedule, people)
        else:
            now, free = temperature.copy(), temperature.copy()
            self.forecast_mass = self.mass_temperature.copy()
        ae, am, b, _, _, _ = self.mass_parameters.T
        self.theta = np.column_stack((np.zeros(len(temperature)), b / (1. + ae + am), np.zeros(len(temperature))))
        self.previous_temperature = temperature.copy()
        self.previous_q = observed_q
        return now, free
