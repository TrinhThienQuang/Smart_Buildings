"""Test whether short cooling pulses reduce shared minimum-airflow overhead.

Only zones already requesting cooling receive a deeper target. All original
comfort limits, equipment constraints and causal identification stay active.
This experimental policy is not selected for submission.
"""
from __future__ import annotations

import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


class PulsedCoolingPolicy(AlignedBandPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 cooling_pulse_k=.5, **options):
        self.cooling_pulse_k = float(cooling_pulse_k)
        if not 0. <= self.cooling_pulse_k <= 1.:
            raise ValueError('Cooling pulse must be between zero and 1 K')
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.pulse_zone_requests = 0
        self.pulse_occupied = False

    def get_action(self, obs):
        self.pulse_occupied = bool(obs[self.comfort_now_idx] > .5)
        return super().get_action(obs)

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        if self.cooling_pulse_k > 0. and self.pulse_occupied and not self.observed_vacant:
            needs_cooling = free > upper
            if np.any(needs_cooling):
                upper = np.asarray(upper).copy()
                upper[needs_cooling] = np.maximum(
                    lower[needs_cooling] + .2,
                    upper[needs_cooling] - self.cooling_pulse_k)
                self.pulse_zone_requests += int(needs_cooling.sum())
        return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
