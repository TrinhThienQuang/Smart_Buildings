"""Score a causal forecast-bias correction against the unchanged v22 model.

The two-call sensor delay is respected. A room uses the correction only if
its recent realized prediction error is lower; actual final commands feed
both prediction scoring and the original online identification.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


class BiasThermalPolicy(VacancyAwareThermalPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 bias_rate=.25, bias_selection=True, **options):
        self.bias_rate = float(bias_rate)
        self.bias_selection = bool(bias_selection)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.bias_queue = deque(maxlen=2)
        self.bias_calls = 0
        self.bias_value = None
        self.bias_mse = None

    def _update(self, temperature):
        if self.bias_value is None:
            self.bias_value = np.zeros(len(temperature))
            self.bias_mse = np.full((2, len(temperature)), .0025)
        if len(self.bias_queue) == 2:
            error = temperature - self.bias_queue[0]
            self.bias_mse = .98 * self.bias_mse + .02 * error ** 2
            self.bias_value = np.clip((1. - self.bias_rate) * self.bias_value
                                      + self.bias_rate * error[0], -.5, .5)
        now, free = super()._update(temperature)
        self.raw_forecast = (now.copy(), free.copy())
        self.bias_selected = (self.bias_selection & (self.bias_calls >= 288)
                              & (self.bias_mse[1] < .9 * self.bias_mse[0]))
        correction = np.where(self.bias_selected, self.bias_value, 0.)
        return now + .5 * correction, free + correction

    def get_action(self, obs):
        action = super().get_action(obs)
        obs = np.asarray(obs, dtype=float)
        now, free = self.raw_forecast
        b = self.theta[:, 1] / 1000.
        predictions = []
        for correction in [0., self.bias_value if self.bias_calls >= 288 else 0.]:
            g, supply, coil = self._physical(action, obs, now + .5 * correction)
            predictions.append((free + correction + b * (coil + g * supply)) / (1. + b * g))
        self.bias_queue.append(np.asarray(predictions))
        self.bias_calls += 1
        return action
