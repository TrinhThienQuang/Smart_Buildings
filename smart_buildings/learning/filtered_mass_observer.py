"""Causal innovation correction of the existing bounded latent-mass model.

Parameters are fitted using the prior fabric estimate. Only after that fit,
an observed air-temperature innovation corrects the latent state. This is an
offline research observer; it cannot issue control actions.
"""
from __future__ import annotations

import numpy as np
from smart_buildings.learning.bounded_mass_observer import BoundedMassObserver


class FilteredMassObserver(BoundedMassObserver):
    process_variance_k2 = .02 ** 2
    model_variance_k2 = .1 ** 2
    maximum_correction_k = .5

    def __init__(self, *args, filter_mass=True, **kwargs):
        self.filter_mass = bool(filter_mass)
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.mass_variance = np.full(len(self.mass_parameters), 4.)
        self.last_mass_correction = np.zeros(len(self.mass_parameters))

    @staticmethod
    def correction(variance, sensitivity, innovation):
        gain = variance * sensitivity / (
            FilteredMassObserver.model_variance_k2 + variance * sensitivity ** 2)
        correction = np.clip(gain * innovation,
                             -FilteredMassObserver.maximum_correction_k,
                             FilteredMassObserver.maximum_correction_k)
        posterior = np.maximum((1. - gain * sensitivity) * variance, 0.)
        return correction, posterior

    def _update(self, temperature):
        innovation = sensitivity = None
        if (self.filter_mass and self.mass_temperature is not None
                and self.previous_temperature is not None and len(self.history) == 2):
            command, obs = self.history[0]
            g, supply, coil = self._physical(command, obs, self.previous_temperature)
            schedule, people = self.forcing_gains(obs)
            predicted = self.transition(self.mass_parameters, self.previous_temperature,
                                        self.mass_temperature, g, supply, coil,
                                        self.outside(obs), schedule, people)
            ae, am, b, _, _, _ = self.mass_parameters.T
            sensitivity = am / (1. + ae + am + b * g / 1000.)
            innovation = temperature - predicted
        now, free = super()._update(temperature)
        if innovation is None:
            return now, free
        correction, posterior = self.correction(self.mass_variance, sensitivity, innovation)
        self.last_mass_correction = (1. - self.mass_rate) * correction
        self.mass_temperature += self.last_mass_correction
        self.mass_variance = ((1. - self.mass_rate) ** 2 * posterior
                              + self.process_variance_k2)
        # Recompute the causal current/free predictions with the corrected
        # fabric state; the parameter fit above never saw this correction.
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
        return now, free
