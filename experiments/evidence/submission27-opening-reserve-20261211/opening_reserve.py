"""Bootstrap opening protection before phase-matched load samples exist."""
import numpy as np


class OpeningReservePolicy(PhaseCalibratedThermalPolicy):
    def __init__(self, *args, opening_reserve=True, **options):
        self.opening_reserve = bool(opening_reserve)
        super().__init__(*args, **options)

    def reset(self):
        super().reset()
        self.reserve_zone_calls = 0

    def _zone_sensor_band(self, obs, zone, lo, hi):
        lower, upper = super()._zone_sensor_band(obs, zone, lo, hi)
        if (not self.opening_reserve or not self.preparing
                or not 0. < self.remaining_hours <= 1./6.+1.e-5
                or min(len(self.opening_load_samples[1]), len(self.opening_load_samples[2])) >= 3):
            return lower, upper
        learned = self.observed_windows[True].get(zone['vav_id'])
        comfort_upper = (float(self.comfort_temp_window[1]) if learned is None
                         else float(learned[1]))
        outside = float(obs[self.ahu_controllers[0]['oat_idx']])
        if outside < comfort_upper-2.:
            return lower, upper
        # 0.25K is the original controller's occupied safety margin. Limit the
        # reserve to the final two preparation calls and the first openings.
        reserve_upper = max(lower+.2, comfort_upper-self.comfort_margin-.25+.1)
        if reserve_upper < upper:
            self.reserve_zone_calls += 1
        return lower, min(upper, reserve_upper)


def make_policy(metadata, action_spec=None, **overrides):
    return OpeningReservePolicy(metadata, action_spec, FROZEN_CONFIG,
                               recovery_model=RECOVERY_MODEL,
                               **dict(FROZEN_OPTIONS, **overrides))
