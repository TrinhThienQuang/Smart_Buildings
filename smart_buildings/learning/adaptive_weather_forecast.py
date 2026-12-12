"""Blend four causal weather forecasts using errors that have already matured.

The schedule/count/water forecasts are unchanged. Only leads up to three
hours adapt; longer leads retain the historical forecast and are not qualified
for control by this experiment. No date, scenario or weather file is read.
"""
from __future__ import annotations

from collections import deque
import numpy as np
from smart_buildings.learning.historical_forcing_forecast import HistoricalForcingForecast


class AdaptiveWeatherForecast(HistoricalForcingForecast):
    maximum_lead = 36
    forgetting = .99

    def __init__(self, *args, adaptive_weather=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.adaptive_weather = bool(adaptive_weather)
        self.weather_predictions = deque(maxlen=self.maximum_lead)
        self.weather_mse = np.ones((self.maximum_lead, 4, len(self.oat_indices)))
        self.weather_samples = np.zeros(self.maximum_lead, dtype=int)

    def _candidates(self):
        history = np.asarray(self.records)
        g = len(self.oat_indices)
        lead = np.arange(self.maximum_lead+1)
        current = history[-1, :g]
        yesterday = history[len(history)-1+lead-288, :g]
        daily = yesterday + current - history[-289, :g]
        slope = np.clip((current-history[-13, :g])/12., -4./12., 4./12.)
        if len(history) >= 301:
            past_slope = (history[-289, :g]-history[-301, :g])/12.
        else:
            past_slope = np.zeros(g)
        damped = 36.*(1.-np.exp(-lead/36.))[:, None]
        persistence = np.broadcast_to(current, daily.shape)
        trend = current + damped*slope
        residual_trend = daily + damped*np.clip(slope-past_slope, -4./12., 4./12.)
        candidates = np.stack([daily, persistence, trend, residual_trend])
        candidates[:, 0] = current
        return candidates

    def update(self, obs):
        super().update(obs)
        current = np.asarray(obs)[self.oat_indices].astype(float)
        count = len(self.weather_predictions)
        if count:
            # Lead h is scored only against the sample arriving h calls
            # after that forecast was created. No unobserved target is used.
            matured = np.stack([self.weather_predictions[-h][:, h]
                                for h in range(1, count+1)])
            error = (matured-current)**2
            self.weather_mse[:count] = (self.forgetting*self.weather_mse[:count]
                                        + (1.-self.forgetting)*error)
            self.weather_samples[:count] += 1
        if self.ready:
            self.weather_predictions.append(self._candidates())

    def predict(self, horizon_steps):
        result = super().predict(horizon_steps)
        if not self.adaptive_weather or horizon_steps == 0:
            return result
        n = min(horizon_steps, self.maximum_lead)
        candidates = self.weather_predictions[-1][:, 1:n+1]
        scores = self.weather_mse[:n].transpose(1, 0, 2)
        weights = 1./(scores+.01)**2
        weights /= weights.sum(axis=0, keepdims=True)
        result['outside'][1:n+1] = np.sum(weights*candidates, axis=0)
        return result
