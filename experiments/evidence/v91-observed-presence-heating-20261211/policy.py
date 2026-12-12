"""Protect startup heating only after actual building presence has been observed."""
import numpy as np
from startup_cooling_guard_policy import StartupCoolingGuardPolicy


class ObservedPresenceHeatingPolicy(StartupCoolingGuardPolicy):
    def __init__(self,*args,startup_heating_guard=True,**kwargs):
        self.startup_heating_guard=bool(startup_heating_guard)
        super().__init__(*args,**kwargs)

    def reset(self):
        super().reset()
        self.heating_guard_zone_calls=0

    def _zone_sensor_band(self,observation,zone,lo,hi):
        lower,upper=super()._zone_sensor_band(observation,zone,lo,hi)
        if (not self.startup_heating_guard or self.last_presence is None or not self.observed_vacant
                or not 1<=self.startup_session_steps<=12):
            return lower,upper
        lower_index,upper_index=zone['lo_idx'],zone['hi_idx']
        if lower_index is None or upper_index is None:
            return lower,upper
        raw_lower,raw_upper=float(observation[lower_index]),float(observation[upper_index])
        if not np.isfinite([raw_lower,raw_upper]).all() or raw_upper<=raw_lower:
            return lower,upper
        protected_lower=raw_lower-.1+self.comfort_margin
        if protected_lower>lower:
            self.heating_guard_zone_calls+=1
        return max(lower,protected_lower),upper
