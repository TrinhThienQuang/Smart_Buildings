"""Delay overnight heating-floor restoration only after recent observed presence."""
import numpy as np
from startup_cooling_guard_policy import StartupCoolingGuardPolicy


class ShortVacancyFloorPolicy(StartupCoolingGuardPolicy):
    def __init__(self,*args,short_vacancy_floor=True,**kwargs):
        self.short_vacancy_floor=bool(short_vacancy_floor)
        super().__init__(*args,**kwargs)

    def reset(self):
        super().reset()
        self.short_floor_zone_calls=0

    def _zone_sensor_band(self,observation,zone,lo,hi):
        lower,upper=super()._zone_sensor_band(observation,zone,lo,hi)
        if (not self.short_vacancy_floor or not self.preparing
                or observation[self.comfort_now_idx]>.5
                or observation[self.comfort_soon_idx]>.5
                or self.last_presence is None
                or self.risk_step-self.last_presence>=288):
            return lower,upper
        reduction=15.*float(np.clip((self.remaining_hours-1.)/2.,0.,1.))
        if reduction>0:
            self.short_floor_zone_calls+=1
        return lower-reduction,upper
