"""Separate cooling setback from heating setback and reset unused hot water."""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.economic_thermal_policy import EconomicThermalPolicy


class NightBandThermalPolicy(EconomicThermalPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,cooling_setback_k=2.,
                 demand_water=False,**options):
        self.cooling_setback_k=float(cooling_setback_k)
        self.demand_water=bool(demand_water)
        super().__init__(building_meta_data,action_spec,config,**options)

    def reset(self):
        super().reset()
        self.cold_water_demand=False
        self.warm_outside_steps=0

    def _zone_sensor_band(self,obs,zone,lo,hi):
        zlo,zhi=super()._zone_sensor_band(obs,zone,lo,hi)
        if not bool(obs[self.comfort_now_idx]>.5) and not bool(obs[self.comfort_soon_idx]>.5):
            zhi+=self.cooling_setback_k-self.setback_k
        return zlo,zhi

    def get_action(self,obs):
        action=super().get_action(obs)
        if self.demand_water:
            outside=min(float(obs[c['oat_idx']]) for c in self.ahu_controllers)
            if outside<float(self.comfort_temp_window[0])-2:
                self.cold_water_demand=True
                self.warm_outside_steps=0
            elif outside>float(self.comfort_temp_window[1])+3:
                self.warm_outside_steps+=1
                if self.warm_outside_steps>=288:self.cold_water_demand=False
            else:self.warm_outside_steps=0
            target=self.water_temperature if self.cold_water_demand else 310.
            action['continuous_action'][self.water_temp_idx]=(target-330.)/20.
            self.history[-1]=({k:v.copy() for k,v in action.items()},np.asarray(obs,dtype=float).copy())
        return action
