"""Experimental late-day room heat storage from participant telemetry only.

Charge within the occupied comfort band for up to two hours before a closing
phase observed on a previous day, only in cold weather near its trailing-day
warm quartile. No weather forecast, private geometry or occupancy labels.
Not qualified for submission; requires reward including thermal repayment.
"""
from collections import deque
import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


class LateWarmStoragePolicy(AlignedBandPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,late_storage=True,**options):
        self.late_storage=bool(late_storage)
        super().__init__(building_meta_data,action_spec,config,**options)

    def reset(self):
        super().reset()
        self.late_outside=deque(maxlen=288)
        self.late_closing_phase=None;self.late_previous_comfort=None
        self.late_storage_active=False;self.late_storage_calls=0
        self.late_storage_zone_calls=0;self.late_storage_days=set();self.late_last_activation=None

    def get_action(self,obs):
        self.late_storage_calls+=1
        comfort=bool(obs[self.comfort_now_idx]>.5)
        hour=float(np.arctan2(obs[self.hod_sin_idx],obs[self.hod_cos_idx])%(2*np.pi))*24/(2*np.pi)
        if self.late_previous_comfort and not comfort:self.late_closing_phase=hour
        self.late_previous_comfort=comfort
        outside=float(obs[self.ahu_controllers[0]['oat_idx']]);self.late_outside.append(outside)
        remaining=None if self.late_closing_phase is None else (self.late_closing_phase-hour)%24
        self.late_storage_active=bool(self.late_storage and comfort and remaining is not None
            and 0.<remaining<=2.+1e-5 and len(self.late_outside)==288
            and max(self.late_outside)-min(self.late_outside)>=2.
            and outside>=float(np.quantile(self.late_outside,.75))
            and outside<float(self.comfort_temp_window[0])-4.)
        return super().get_action(obs)

    def _zone_sensor_band(self,obs,zone,lo,hi):
        zlo,zhi=super()._zone_sensor_band(obs,zone,lo,hi)
        if self.late_storage_active and not self.preparing and not self.observed_vacant:
            target=max(zlo,min(zlo+1.,zhi-.5))
            if target>zlo+1e-9:
                self.late_storage_zone_calls+=1
                self.late_storage_days.add((self.late_storage_calls-1)//288)
                self.late_last_activation=self.late_storage_calls-1
            zlo=target
        return zlo,zhi
