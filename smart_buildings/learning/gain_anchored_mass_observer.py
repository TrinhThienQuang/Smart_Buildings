"""Identify slow thermal forcing while retaining the causal fast HVAC gain.

With b=B*(1+ae+am), the implicit model's instantaneous HVAC coefficient is
exactly B from our independent difference model. Fit ae/am/gains/drift after
moving B*Q to the target. This avoids identifying HVAC gain solely from the
strongly correlated steady heating and outside-temperature histories.
This research observer cannot issue actions.
"""
from __future__ import annotations

import numpy as np
from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver
from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy


class GainAnchoredMassObserver(FilteredMassObserver):
    def __init__(self, building_meta_data, action_spec, config=None, *, gain_anchor=True, **kwargs):
        self.gain_anchor = bool(gain_anchor)
        self.gain_inputs = (building_meta_data, action_spec, config)
        super().__init__(building_meta_data, action_spec, config, **kwargs)

    def reset(self):
        super().reset()
        self.gain_observer = None
        self.anchor_scale = np.array([20., 5., 1., 1., 1.])
        precision = 1./(np.array([.001, .03, .03, .01, .001])*self.anchor_scale**2)
        self.anchor_gram = np.tile(np.diag(precision), (len(self.mass_parameters), 1, 1))
        self.anchor_rhs = self.mass_parameters[:, [0, 1, 3, 4, 5]]*self.anchor_scale*precision

    def _update(self, temperature):
        if not self.gain_anchor:
            return super()._update(temperature)
        if self.gain_observer is None:
            self.gain_observer = FastThermalLoadPolicy(*self.gain_inputs, variant='load_v2')
        self.gain_observer.history = self.history
        self.gain_observer._update(temperature)
        gain = self.gain_observer.theta[:, 1].copy()
        if self.mass_temperature is None:
            self.mass_temperature = temperature.copy()
        innovation = sensitivity = observed_q = None
        if len(self.history) == 2:
            command, obs = self.history[0]
            g, supply, coil = self._physical(command, obs, self.previous_temperature)
            observed_q = coil+g*(supply-temperature)
            schedule, people = self.forcing_gains(obs)
            predicted = self.transition(self.mass_parameters, self.previous_temperature,
                            self.mass_temperature, g, supply, coil, self.outside(obs), schedule, people)
            ae, am, b, _, _, _ = self.mass_parameters.T
            sensitivity = am/(1.+ae+am+b*g/1000.)
            innovation = temperature-predicted
            known = gain*observed_q/1000.
            phi = np.column_stack((self.outside(obs)-temperature+known,
                                   self.mass_temperature-temperature+known,
                                   np.full(len(temperature), schedule),
                                   np.full(len(temperature), people), np.ones(len(temperature))))
            delta = temperature-self.previous_temperature
            free_parameters = self.mass_parameters[:, [0, 1, 3, 4, 5]]
            prediction = np.einsum('ni,ni->n', free_parameters, phi)
            target = prediction+np.clip(delta-known-prediction, -2., 2.)
            scaled = phi/self.anchor_scale
            self.anchor_gram = .998*self.anchor_gram+np.einsum('ni,nj->nij', scaled, scaled)
            self.anchor_rhs = .998*self.anchor_rhs+scaled*target[:, None]
            lower = np.array([0., 0., 0., 0., -.5])*self.anchor_scale
            upper = np.array([.5, 3., 5., 3., .5])*self.anchor_scale
            fitted = self.solve_box(self.anchor_gram, self.anchor_rhs,
                           free_parameters*self.anchor_scale, lower, upper)
            self.mass_parameters[:, [0, 1, 3, 4, 5]] = fitted/self.anchor_scale
            self.model_updates += 1
        self.mass_parameters[:, 2] = gain*(1.+self.mass_parameters[:, 0]+self.mass_parameters[:, 1])
        if self.previous_temperature is not None:
            self.mass_temperature += self.mass_rate*(temperature-self.mass_temperature)
        if innovation is not None and self.filter_mass:
            correction, posterior = self.correction(self.mass_variance, sensitivity, innovation)
            self.last_mass_correction = (1.-self.mass_rate)*correction
            self.mass_temperature += self.last_mass_correction
            self.mass_variance = (1.-self.mass_rate)**2*posterior+self.process_variance_k2
        if self.history and observed_q is not None:
            command, previous_obs = self.history[-1]
            g, supply, coil = self._physical(command, previous_obs, temperature)
            schedule, people = self.forcing_gains(previous_obs)
            now = self.transition(self.mass_parameters, temperature, self.mass_temperature,
                       g, supply, coil, self.outside(previous_obs), schedule, people)
            self.forecast_mass = self.mass_temperature+self.mass_rate*(now-self.mass_temperature)
            current = self.current_observation if self.current_observation is not None else previous_obs
            schedule, people = self.forcing_gains(current)
            zero = np.zeros(len(temperature))
            free = self.transition(self.mass_parameters, now, self.forecast_mass,
                       zero, zero, zero, self.outside(current), schedule, people)
        else:
            now, free = temperature.copy(), temperature.copy()
            self.forecast_mass = self.mass_temperature.copy()
        self.theta = np.column_stack((np.zeros(len(temperature)), gain, np.zeros(len(temperature))))
        self.previous_temperature = temperature.copy()
        self.previous_q = observed_q
        return now, free
