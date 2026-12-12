"""Causal per-zone selection of two online observers on actual sent commands.

Prediction errors are scored only when the delayed room sensor realizes them,
two calls later. Keep v22 schedules and allocation; replace its forecast only
after one day and only where the exchange observer has 10% lower recent MSE.
"""
from __future__ import annotations

from collections import deque
import numpy as np

from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy
from smart_buildings.learning.exchange_thermal_observer import ExchangeThermalObserver


class EnsembleThermalPolicy(VacancyAwareThermalPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 observer_selection=True, **options):
        self.observer_selection = bool(observer_selection)
        self.observer_inputs = (building_meta_data, action_spec, config)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.observers = None
        self.forecast_queue = deque(maxlen=2)
        self.forecast_calls = 0
        self.forecast_mse = None
        self.selected_exchange = None
        self.current_observation = None

    def _update(self, temperature):
        if not self.observer_selection:
            return super()._update(temperature)
        if self.observers is None:
            self.observers = (
                FastThermalLoadPolicy(*self.observer_inputs, variant='load_v2'),
                ExchangeThermalObserver(*self.observer_inputs, variant='load_v2'))
            self.forecast_mse = np.full((2, len(temperature)), .0025)
        if len(self.forecast_queue) == 2:
            self.forecast_mse = (.98 * self.forecast_mse
                                 + .02 * (temperature - self.forecast_queue[0]) ** 2)
        self.selected_exchange = ((self.forecast_calls >= 288)
                                  & (self.forecast_mse[1] < .9 * self.forecast_mse[0]))
        self.observer_forecasts = []
        for observer in self.observers:
            # Parent get_action appends the final command once. Both observers
            # learn this shared actual history, never their own proposals.
            observer.history = self.history
            observer.current_observation = self.current_observation
            now, free = observer._update(temperature)
            self.observer_forecasts.append((now, free, observer.theta.copy()))
        old, new = self.observer_forecasts
        choose = self.selected_exchange
        self.theta = np.where(choose[:, None], new[2], old[2])
        self.model_updates = self.observers[0].model_updates
        return np.where(choose, new[0], old[0]), np.where(choose, new[1], old[1])

    def get_action(self, obs):
        self.current_observation = np.asarray(obs, dtype=float)
        action = super().get_action(obs)
        if self.observer_selection:
            predictions = []
            for observer, (now, free, theta) in zip(self.observers, self.observer_forecasts):
                g, supply, coil = observer._physical(action, self.current_observation, now)
                b = theta[:, 1] / 1000.
                predictions.append((free + b * (coil + g * supply)) / (1. + b * g))
            self.forecast_queue.append(np.asarray(predictions))
            self.forecast_calls += 1
        return action
