"""Use learned next-mode windows on the last command before a schedule edge."""
import numpy as np
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy


class MeterTransitionPolicy(JointEnergyPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *, anticipate_transition=True, **options):
        self.anticipate_transition = anticipate_transition
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.edge_ticks = {}
        self.last_tick = None
        self.last_mode = None
        self.next_mode = None
        self.added_margin = 0.
        self.edge_zone_calls = 0

    def get_action(self, obs):
        tick = int(np.rint(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) * 288 / (2*np.pi))) % 288
        mode = bool(obs[self.comfort_now_idx] > .5)
        soon = bool(obs[self.comfort_soon_idx] > .5)
        regular_step = self.last_tick is not None and (tick-self.last_tick) % 288 == 1
        if regular_step and mode != self.last_mode:
            self.edge_ticks[mode] = tick
        self.next_mode = None
        if (self.anticipate_transition and regular_step and soon != mode
                and self.edge_ticks.get(soon) == (tick+1) % 288):
            self.next_mode = soon
        self.last_mode, self.last_tick = mode, tick
        return super().get_action(obs)

    def _effective_schedule_band(self, obs):
        lo, hi, comfort, soon = super()._effective_schedule_band(obs)
        self.added_margin = .25 if comfort or soon else .1
        return lo, hi, comfort, soon

    def _zone_sensor_band(self, obs, zone, lo, hi):
        parent = super()._zone_sensor_band(obs, zone, lo, hi)
        if self.next_mode is None or self.observed_vacant:
            return parent
        window = self.observed_windows[self.next_mode].get(zone['vav_id'])
        if window is None:
            return parent
        self.edge_zone_calls += 1
        return (float(window[0]) + self.comfort_margin - self.added_margin,
                float(window[1]) - self.comfort_margin + self.added_margin)
