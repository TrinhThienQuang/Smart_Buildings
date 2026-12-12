"""Early heating of observed cold rooms with unchanged vacant night floors.

Extend the frozen no-pressure joint controller only during its already inferred
preparation period. A room observed more than4K below its previously observed
occupied target starts an early3h ramp. Never relax the parent's heating target.
No hidden temperatures, occupancy labels or weather forecast enter control.
"""
import numpy as np
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy


class ColdDebtPreparationPolicy(JointEnergyPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,cold_debt_preparation=True,**options):
        self.cold_debt_preparation=bool(cold_debt_preparation)
        super().__init__(building_meta_data,action_spec,config,**options)

    def reset(self):
        super().reset()
        self.cold_debt_trajectories={}
        self.cold_debt_calls=0;self.cold_debt_zone_calls=0;self.cold_debt_days=set()

    def get_action(self,obs):
        self.cold_debt_calls+=1
        return super().get_action(obs)

    def _effective_schedule_band(self,obs):
        result=super()._effective_schedule_band(obs)
        if not self.preparing:self.cold_debt_trajectories.clear()
        return result

    def _zone_sensor_band(self,obs,zone,lo,hi):
        zlo,zhi=super()._zone_sensor_band(obs,zone,lo,hi)
        if (not self.cold_debt_preparation or not self.preparing or self.opening_phase is None
            or self.observed_vacant or bool(obs[self.comfort_now_idx]>.5)):
            return zlo,zhi
        key=zone['vav_id'];window=self.observed_windows[True].get(key)
        if window is None:return zlo,zhi
        final=float(window[0])+self.comfort_margin
        if key not in self.cold_debt_trajectories and self.remaining_hours>1.+1e-5:
            observed=float(obs[zone['temp_idx']])*self._zone_std+self._zone_mean
            if observed<final-4.:
                self.cold_debt_trajectories[key]=(observed,self.remaining_hours,final)
        if key in self.cold_debt_trajectories:
            initial,duration,final=self.cold_debt_trajectories[key]
            target=final+(initial-final)*float(np.clip(self.remaining_hours/duration,0.,1.))-.1
            if target>zlo+1e-8:
                self.cold_debt_zone_calls+=1;self.cold_debt_days.add((self.cold_debt_calls-1)//288)
            zlo=max(zlo,target)
        return zlo,zhi
