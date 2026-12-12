"""Learn schedule phase from public comfort flags to start recovery earlier.

No date, scenario ID or future weather is assumed. Until one opening has been
observed the authoritative one-hour comfort_soon signal is used unchanged.
"""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.economic_thermal_policy import EconomicThermalPolicy


class PredictiveScheduleThermalPolicy(EconomicThermalPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,warmup_hours=3.,**options):
        self.warmup_hours=float(warmup_hours)
        super().__init__(building_meta_data,action_spec,config,**options)

    def reset(self):
        super().reset()
        self.observed_opening_phase=None
        self.last_soon=False
        self.anticipating=False

    def _effective_schedule_band(self,obs):
        lo,hi,comfort,soon=super()._effective_schedule_band(obs)
        hour=float(np.arctan2(obs[self.hod_sin_idx],obs[self.hod_cos_idx])%(2*np.pi))*24/(2*np.pi)
        if soon and not comfort and not self.last_soon:
            self.observed_opening_phase=(hour+1.)%24
        self.last_soon=soon
        self.anticipating=False
        if self.observed_opening_phase is not None and not comfort and not soon:
            remaining=(self.observed_opening_phase-hour)%24
            # Observation clock and schedule clock may have different zones.
            # Infer their offset from an actual opening rather than assuming it.
            offset=(self.observed_opening_phase-self.morning_start_hour+12)%24-12
            day_angle=np.arctan2(obs[self.dow_sin_idx],obs[self.dow_cos_idx])%(2*np.pi)
            clock_day=int(np.rint(day_angle*7/(2*np.pi)))%7
            local_clock=hour-offset
            schedule_day=(clock_day+int(np.floor(local_clock/24)))%7
            self.anticipating=(0<remaining<=self.warmup_hours+1e-5 and schedule_day<5)
            if self.anticipating:
                lo,hi=map(float,self.comfort_temp_window)
                soon=True
        return lo,hi,comfort,soon
