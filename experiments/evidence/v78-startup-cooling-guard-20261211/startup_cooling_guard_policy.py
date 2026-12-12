"""Keep occupied cooling protection during the first hour of a new session."""

import numpy as np

from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy


class StartupCoolingGuardPolicy(LayoutRecoveryPolicy):
    """Protect cooling through early zero-count observations using current bands."""

    def __init__(self, building_meta_data, action_spec, config=None, *,
                 startup_cooling_guard=True, **options):
        self.startup_cooling_guard = bool(startup_cooling_guard)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.startup_previous_comfort = False
        self.startup_session_steps = 0
        self.startup_guard_zone_calls = 0

    def get_action(self, obs):
        comfortable = bool(obs[self.comfort_now_idx] > .5)
        if comfortable:
            self.startup_session_steps = (
                self.startup_session_steps + 1
                if self.startup_previous_comfort else 1
            )
        else:
            self.startup_session_steps = 0
        self.startup_previous_comfort = comfortable
        return super().get_action(obs)

    def _zone_sensor_band(self, obs, zone, lo, hi):
        lower, upper = super()._zone_sensor_band(obs, zone, lo, hi)
        if (not self.startup_cooling_guard or not self.observed_vacant
                or not 1 <= self.startup_session_steps <= 12):
            return lower, upper

        lower_index, upper_index = zone['lo_idx'], zone['hi_idx']
        if lower_index is None or upper_index is None:
            return lower, upper
        raw_lower, raw_upper = float(obs[lower_index]), float(obs[upper_index])
        if (not np.isfinite(raw_lower) or not np.isfinite(raw_upper)
                or raw_upper <= raw_lower):
            return lower, upper

        # Vacancy makes the allocator subtract its unoccupied 0.1 K margin.
        protected_upper = raw_upper + .1 - self.comfort_margin
        if protected_upper < upper:
            self.startup_guard_zone_calls += 1
        return lower, min(upper, protected_upper)
