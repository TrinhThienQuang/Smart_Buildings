"""Apply deeper heating setback only with sufficient time to restore the night floor."""
import numpy as np
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy


class TimedVacantFloorPolicy(JointEnergyPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *, timed_floor=True, **options):
        self.timed_floor = bool(timed_floor)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.floor_reduction = 0.
        self.floor_zone_calls = 0
        self.floor_call = 0
        self.floor_active_days = set()

    def get_action(self, obs):
        self.floor_call += 1
        return super().get_action(obs)

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        self.floor_reduction = 0.
        if (not self.timed_floor or self.opening_phase is None or self.preparing
                or obs[self.comfort_now_idx] > .5 or obs[self.comfort_soon_idx] > .5
                or self.occupancy_index is None):
            return result
        count = float(obs[self.occupancy_index])*self.occupancy_std + self.occupancy_mean
        if abs(count) > 1.e-8:
            return result
        hour = float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) % (2*np.pi)) * 24 / (2*np.pi)
        offset = (self.opening_phase - self.morning_start_hour + 12) % 24 - 12
        weekday_angle = np.arctan2(obs[self.dow_sin_idx], obs[self.dow_cos_idx]) % (2*np.pi)
        day = (int(np.rint(weekday_angle*7/(2*np.pi))) + int(np.floor((hour-offset)/24))) % 7
        local_hour = (hour-offset) % 24
        days_forward = int(local_hour >= self.morning_start_hour)
        while (day + days_forward) % 7 >= 5:
            days_forward += 1
        hours_to_open = 24*days_forward + self.morning_start_hour-local_hour
        self.floor_reduction = 15.*float(np.clip((hours_to_open-3.)/3., 0., 1.))
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        lower, upper = super()._zone_sensor_band(obs, zone, lo, hi)
        if self.floor_reduction > 0:
            self.floor_zone_calls += 1
            self.floor_active_days.add((self.floor_call-1)//288)
        return lower-self.floor_reduction, upper
