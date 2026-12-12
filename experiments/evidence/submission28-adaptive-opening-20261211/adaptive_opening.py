"""Stop startup protection after repeated absence past learned arrival timing.

The current occupancy sensor and first-positive phases from earlier sessions
are sufficient. Holidays, dates and future people are never policy inputs.
"""
from collections import deque
import numpy as np


class AdaptiveOpeningPolicy(PhaseCalibratedThermalPolicy):
    def __init__(self, *args, adaptive_opening_guard=True, **options):
        self.adaptive_opening_guard = bool(adaptive_opening_guard)
        super().__init__(*args, **options)

    def reset(self):
        super().reset()
        self.arrival_first_phases = deque(maxlen=5)
        self.arrival_seen_in_session = False
        self.arrival_previous_mode = False
        self.arrival_expired_calls = 0
        self.arrival_current_limit = 12

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float)
        mode = bool(obs[self.comfort_now_idx] > .5)
        phase = (self.startup_session_steps+1 if self.arrival_previous_mode else 1) if mode else 0
        if not mode or not self.arrival_previous_mode:
            self.arrival_seen_in_session = False
        count = (float(obs[self.occupancy_index])*self.occupancy_std+self.occupancy_mean
                 if self.occupancy_index is not None else 1.)
        # Two extra calls allow for the delayed occupancy/temperature signals.
        self.arrival_current_limit = (min(12, max(3, max(self.arrival_first_phases)+2))
                                      if len(self.arrival_first_phases) >= 3 else 12)
        expired = (self.adaptive_opening_guard and mode and abs(count) < 1.e-8
                   and self.arrival_current_limit < phase <= 12)
        cooling, heating = self.startup_cooling_guard, self.startup_heating_guard
        if expired:
            self.startup_cooling_guard = False
            self.startup_heating_guard = False
            self.arrival_expired_calls += 1
        try:
            command = super().get_action(obs)
        finally:
            self.startup_cooling_guard, self.startup_heating_guard = cooling, heating
        if mode and count > 1.e-8 and not self.arrival_seen_in_session:
            self.arrival_first_phases.append(phase)
            self.arrival_seen_in_session = True
        self.arrival_previous_mode = mode
        return command


def make_policy(metadata, action_spec=None, **overrides):
    return AdaptiveOpeningPolicy(metadata, action_spec, FROZEN_CONFIG,
                                 recovery_model=RECOVERY_MODEL,
                                 **dict(FROZEN_OPTIONS, **overrides))
