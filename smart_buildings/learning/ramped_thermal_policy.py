"""Causal morning recovery along a temperature trajectory, not a step target."""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.night_band_thermal_policy import NightBandThermalPolicy


class RampedThermalPolicy(NightBandThermalPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,recovery_hours=3.,**options):
        self.recovery_hours=float(recovery_hours)
        super().__init__(building_meta_data,action_spec,config,**options)

    def reset(self):
        super().reset()
        self.opening_phase=None
        self.previous_soon=False
        self.preparing=False
        self.remaining_hours=0.
        self.zone_recovery={}

    def _effective_schedule_band(self,obs):
        result=super()._effective_schedule_band(obs)
        _,_,comfort,soon=result
        hour=float(np.arctan2(obs[self.hod_sin_idx],obs[self.hod_cos_idx])%(2*np.pi))*24/(2*np.pi)
        if soon and not comfort and not self.previous_soon:self.opening_phase=(hour+1.)%24
        self.previous_soon=soon
        self.preparing=False
        if not comfort and self.opening_phase is not None:
            remaining=(self.opening_phase-hour)%24
            offset=(self.opening_phase-self.morning_start_hour+12)%24-12
            angle=np.arctan2(obs[self.dow_sin_idx],obs[self.dow_cos_idx])%(2*np.pi)
            day=(int(np.rint(angle*7/(2*np.pi)))+int(np.floor((hour-offset)/24)))%7
            self.preparing=bool(soon or (day<5 and 0<remaining<=self.recovery_hours+1e-5))
            self.remaining_hours=remaining
        if not self.preparing:
            self.zone_recovery.clear()
            return result
        # Zone-specific trajectories below set the cooling band. Returning
        # unoccupied mode prevents the parent from clamping them immediately
        # to the final comfort upper bound. Heating still gets authoritative
        # one-hour preparation through _zone_sensor_band.
        return float(self.eco_temp_window[0]),float(self.eco_temp_window[1]),False,False

    def _zone_sensor_band(self,obs,zone,lo,hi):
        zlo,zhi=super()._zone_sensor_band(obs,zone,lo,hi)
        if not self.preparing:return zlo,zhi
        final=float(self.comfort_temp_window[1])-self.comfort_margin
        if zone['vav_id'] not in self.zone_recovery:
            current=float(obs[zone['temp_idx']])*self._zone_std+self._zone_mean
            self.zone_recovery[zone['vav_id']]=(max(current,final),max(self.remaining_hours,1/12))
        initial,duration=self.zone_recovery[zone['vav_id']]
        target=final+(initial-final)*float(np.clip(self.remaining_hours/duration,0.,1.))
        zhi=target+.1  # Parent's unoccupied safety margin is .1 K.
        if bool(obs[self.comfort_soon_idx]>.5):
            zlo=max(zlo,float(self.comfort_temp_window[0])+self.comfort_margin-.1)
        return zlo,zhi
