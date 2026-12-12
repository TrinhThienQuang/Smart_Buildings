"""Observer-only causal difference model with separate coil and air gains.

Retain the original public-equipment inference and actual two-call history;
only thermal identification changes. Net/contrast coordinates regularize two
large opposing powers. No geometry-derived coefficients, privileged state or
future inputs enter this prototype, which cannot issue control commands.
"""
from __future__ import annotations

import numpy as np
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy


class TwoSourceThermalObserver(ThermalLoadPolicy):
    def __init__(self, *args, two_sources=True, **kwargs):
        self.two_sources = bool(two_sources)
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        n = len(self.theta)
        # [inertia, average source gain, coil-minus-air gain, drift].
        self.source_parameters = np.tile([.55, .35, 0., 0.], (n, 1))
        self.source_covariance = np.tile(np.diag([.1, 1., .002, .002]), (n, 1, 1))
        self.previous_coil = None
        self.previous_air = None

    def get_action(self, obs):
        raise NotImplementedError('Observer only; supply recorded actual commands through history')

    @staticmethod
    def gains(parameters):
        return parameters[:, 1]+parameters[:, 2]/2., parameters[:, 1]-parameters[:, 2]/2.

    @staticmethod
    def transition(parameters, temperature, delta, old_coil, old_air, g, supply, coil):
        bc, ba = TwoSourceThermalObserver.gains(parameters)
        bc, ba = bc/1000., ba/1000.
        numerator = (temperature+parameters[:, 0]*delta+parameters[:, 3]
                     +bc*(coil-old_coil)+ba*(g*supply-old_air))
        return numerator/(1.+ba*g)

    def _update(self, temperature):
        if not self.two_sources:
            return super()._update(temperature)
        delta = None if self.previous_temperature is None else temperature-self.previous_temperature
        observed_coil = observed_air = None
        if len(self.history) == 2:
            action, old_obs = self.history[0]
            g, supply, observed_coil = self._physical(action, old_obs, self.previous_temperature)
            observed_air = g*(supply-temperature)
            if self.previous_coil is not None and self.previous_delta is not None:
                dc = (observed_coil-self.previous_coil)/1000.
                da = (observed_air-self.previous_air)/1000.
                phi = np.column_stack((self.previous_delta, dc+da, (dc-da)/2., np.ones(len(temperature))))
                pphi = np.einsum('nij,nj->ni', self.source_covariance, phi)
                gain = pphi/(.998+np.einsum('ni,ni->n', phi, pphi))[:, None]
                residual = np.clip(delta-np.einsum('ni,ni->n', self.source_parameters, phi), -2., 2.)
                self.source_parameters += gain*residual[:, None]
                self.source_parameters[:, 0] = np.clip(self.source_parameters[:, 0], .05, .9)
                self.source_parameters[:, 1] = np.clip(self.source_parameters[:, 1], .03, 3.)
                mean = self.source_parameters[:, 1]
                lower = np.maximum(2.*(.03-mean), 2.*(mean-3.))
                upper = np.minimum(2.*(3.-mean), 2.*(mean-.03))
                self.source_parameters[:, 2] = np.clip(self.source_parameters[:, 2], lower, upper)
                self.source_parameters[:, 3] = np.clip(self.source_parameters[:, 3], -.15, .15)
                self.source_covariance = (self.source_covariance-np.einsum('ni,nj->nij', gain, pphi))/.998
                self.model_updates += 1
        if delta is None:
            delta = np.zeros_like(temperature)
        if self.history and observed_coil is not None:
            action, previous_obs = self.history[-1]
            g, supply, coil = self._physical(action, previous_obs, temperature)
            now = self.transition(self.source_parameters, temperature, delta,
                                  observed_coil, observed_air, g, supply, coil)
            last_air = g*(supply-now)
            zero = np.zeros_like(temperature)
            free = self.transition(self.source_parameters, now, now-temperature,
                                   coil, last_air, zero, zero, zero)
        else:
            now, free = temperature.copy(), temperature.copy()
        self.previous_delta = delta.copy()
        self.previous_temperature = temperature.copy()
        self.previous_coil = None if observed_coil is None else observed_coil.copy()
        self.previous_air = None if observed_air is None else observed_air.copy()
        self.previous_q = None if observed_coil is None else (observed_coil+observed_air).copy()
        self.theta = self.source_parameters[:, [0, 1, 3]].copy()
        return now, np.clip(free, temperature-10., temperature+10.)

    def predict_command(self, command, obs, now, free):
        g, supply, coil = self._physical(command, obs, now)
        if not self.two_sources:
            b = self.theta[:, 1]/1000.
            return (free+b*(coil+g*supply))/(1.+b*g)
        bc, ba = self.gains(self.source_parameters)
        return (free+bc*coil/1000.+ba*g*supply/1000.)/(1.+ba*g/1000.)
