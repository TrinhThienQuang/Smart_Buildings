"""Store free cooling before opening, using only current outside temperature."""
from __future__ import annotations
from smart_buildings.learning.predictive_schedule_thermal_policy import PredictiveScheduleThermalPolicy


class EconomizerPrecoolPolicy(PredictiveScheduleThermalPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,precool_k=2.,**options):
        self.precool_k=float(precool_k)
        super().__init__(building_meta_data,action_spec,config,**options)
        self.zone_oat={z['vav_id']:ctrl['oat_idx'] for ctrl in self.ahu_controllers for z in ctrl['zones']}

    def reset(self):
        super().reset()
        self.precool_zones=set()
        self.preparing=False

    def _effective_schedule_band(self,obs):
        result=super()._effective_schedule_band(obs)
        if self.anticipating:
            # The learned three-hour window is for free cooling only. Preserve
            # night heating targets until authoritative comfort_soon arrives.
            result=(float(self.eco_temp_window[0])-self.setback_k,
                    float(self.eco_temp_window[1])+self.setback_k,False,True)
        self.preparing=bool(result[3] and not result[2])
        if not self.preparing:self.precool_zones.clear()
        return result

    def _zone_sensor_band(self,obs,zone,lo,hi):
        zlo,zhi=super()._zone_sensor_band(obs,zone,lo,hi)
        if self.preparing:
            target=float(self.comfort_temp_window[1])-self.precool_k
            oat=float(obs[self.zone_oat[zone['vav_id']]])
            current=float(obs[zone['temp_idx']])*self._zone_std+self._zone_mean
            if oat<target-.5 and current>self.comfort_temp_window[1]-.25:
                self.precool_zones.add(zone['vav_id'])
            if zone['vav_id'] in self.precool_zones and oat<target:
                zhi=min(zhi,target)
        return zlo,zhi
