"""Reduce occupied steady-state safety margins using matured one-step errors.

Keep the original margin around schedule changes, preparation and vacancy.
Predictions are evaluated two calls later against the delayed room sensor.
One-sided room quantiles never enlarge the margin beyond the baseline.
This experiment requires actual closed-loop reward and comfort validation.
"""
from __future__ import annotations

from collections import deque
import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


class CalibratedMarginPolicy(AlignedBandPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 calibrate_margins=True, margin_history=144, margin_min_samples=72,
                 margin_recent_samples=12, margin_settle_steps=36,
                 minimum_margin_k=.01, margin_padding_k=.01, **options):
        self.calibrate_margins = bool(calibrate_margins)
        self.margin_history = int(margin_history)
        self.margin_min_samples = int(margin_min_samples)
        self.margin_recent_samples = int(margin_recent_samples)
        self.margin_settle_steps = int(margin_settle_steps)
        self.minimum_margin_k = float(minimum_margin_k)
        self.margin_padding_k = float(margin_padding_k)
        if not 1 <= self.margin_min_samples <= self.margin_history:
            raise ValueError('Invalid margin history/minimum samples')
        if min(self.margin_recent_samples, self.margin_settle_steps) < 1:
            raise ValueError('Need positive context sample counts')
        super().__init__(building_meta_data, action_spec, config, **options)
        if self.calibrate_margins and not 0. <= self.minimum_margin_k <= self.comfort_margin:
            raise ValueError('Minimum margin must be within the baseline margin')
        self.margin_zone_index = {z['vav_id']: i for i, z in enumerate(self.zones)}

    def reset(self):
        super().reset()
        self.margin_predictions = deque(maxlen=2)
        self.margin_errors = deque(maxlen=self.margin_history)
        self.margin_steady_steps = 0
        self.margin_session_samples = 0
        self.margin_context = False
        self.previous_margin_comfort = False
        self.heating_margins = self.cooling_margins = None
        self.calibrated_zone_calls = 0

    def _update(self, temperature):
        if self.calibrate_margins:
            if (len(self.margin_predictions) == 2 and self.margin_predictions[0][1]
                    and self.margin_context and not self.observed_vacant):
                self.margin_errors.append(temperature-self.margin_predictions[0][0])
                self.margin_session_samples += 1
            self.heating_margins = np.full(len(temperature), self.comfort_margin)
            self.cooling_margins = np.full(len(temperature), self.comfort_margin)
            if (len(self.margin_errors) >= self.margin_min_samples
                    and self.margin_session_samples >= self.margin_recent_samples):
                errors = np.asarray(self.margin_errors)
                self.heating_margins = np.clip(np.quantile(-errors, .95, axis=0)+self.margin_padding_k,
                                               self.minimum_margin_k, self.comfort_margin)
                self.cooling_margins = np.clip(np.quantile(errors, .95, axis=0)+self.margin_padding_k,
                                               self.minimum_margin_k, self.comfort_margin)
        return super()._update(temperature)

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if (self.calibrate_margins and self.margin_context and not self.observed_vacant
                and not self.preparing and self.heating_margins is not None
                and self.margin_session_samples >= self.margin_recent_samples):
            index = self.margin_zone_index[zone['vav_id']]
            zlo += self.heating_margins[index]-self.comfort_margin
            zhi -= self.cooling_margins[index]-self.comfort_margin
            if min(self.heating_margins[index], self.cooling_margins[index]) < self.comfort_margin:
                self.calibrated_zone_calls += 1
        return zlo, zhi

    def get_action(self, obs):
        if not self.calibrate_margins:
            return super().get_action(obs)
        comfortable = bool(obs[self.comfort_now_idx] > .5)
        if comfortable and self.previous_margin_comfort:
            self.margin_steady_steps += 1
        else:
            self.margin_steady_steps = int(comfortable)
            self.margin_session_samples = 0
        count = (float(obs[self.occupancy_index])*self.occupancy_std+self.occupancy_mean
                 if self.occupancy_index is not None else 1.)
        self.margin_context = bool(comfortable and self.margin_steady_steps >= self.margin_settle_steps
                                   and count > 1e-8)
        if not self.margin_context:
            self.margin_session_samples = 0
        action = super().get_action(obs)
        now, free = self.diagnostic['now'], self.diagnostic['free']
        g, supply, coil = self._physical(action, np.asarray(obs, dtype=float), now)
        b = self.theta[:, 1]/1000.
        prediction = (free+b*(coil+g*supply))/(1.+b*g)
        valid = self.margin_context and not self.observed_vacant and not self.preparing
        self.margin_predictions.append((prediction.copy(), valid))
        self.previous_margin_comfort = comfortable
        return action
