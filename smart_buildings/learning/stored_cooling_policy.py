"""Use the comfort deadband as storage when observed days have a hot swing.

Storage is enabled by the past 24 hours of outside-air telemetry, never a
weather forecast or scenario identifier. Flat tropical weather leaves it off.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from smart_buildings.learning.ramped_thermal_policy import RampedThermalPolicy


class StoredCoolingPolicy(RampedThermalPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,storage_k=2.5,**options):
        self.storage_k=float(storage_k)
        super().__init__(building_meta_data,action_spec,config,**options)

    def reset(self):
        super().reset()
        self.outside_history=deque(maxlen=288)
        self.storage_targets={}

    def get_action(self,obs):
        outside=float(obs[self.ahu_controllers[0]['oat_idx']])
        self.outside_history.append(outside)
        return super().get_action(obs)

    def _effective_schedule_band(self,obs):
        result=super()._effective_schedule_band(obs)
        if not self.preparing:self.storage_targets.clear()
        return result

    def _zone_sensor_band(self,obs,zone,lo,hi):
        zlo,zhi=super()._zone_sensor_band(obs,zone,lo,hi)
        if not self.preparing:return zlo,zhi
        if zone['vav_id'] not in self.storage_targets and len(self.outside_history)==288:
            swing=max(self.outside_history)-min(self.outside_history)
            outside=float(obs[self.ahu_controllers[0]['oat_idx']])
            depth=self.storage_k*float(np.clip((swing-4.)/6.,0.,1.))
            if outside>float(self.comfort_temp_window[1]) and depth>.05:
                self.storage_targets[zone['vav_id']]=max(
                    float(self.comfort_temp_window[0])+self.comfort_margin+.2,
                    float(self.comfort_temp_window[1])-depth)
        if zone['vav_id'] in self.storage_targets:
            initial,duration=self.zone_recovery[zone['vav_id']]
            final=self.storage_targets[zone['vav_id']]
            target=final+(max(initial,final)-final)*float(np.clip(self.remaining_hours/duration,0.,1.))
            zhi=target+.1
        return zlo,zhi
