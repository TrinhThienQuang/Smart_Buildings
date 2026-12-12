"""Predict cold-room recovery deficits two hours before opening from past telemetry."""
from collections import deque
import numpy as np
from smart_buildings.learning.timed_vacant_floor_policy import TimedVacantFloorPolicy


def recovery_features(policy, obs, commands, switches, window, age):
    """Last 289 participant observations and the intervening 288 issued actions."""
    temp=obs[:,policy.t_indices].astype(float)*policy._zone_std+policy._zone_mean
    oat=obs[:,policy.ahu_controllers[0]['oat_idx']].astype(float)
    debt=np.maximum(window-temp,0.)
    heat=(commands[:,policy.valve_indices].astype(float)+1)/2*np.sqrt(
        np.maximum(0.,(commands[:,policy.water_pressure_idx].astype(float)+1)/2))[:,None]*switches[:,policy.water_discrete_idx,None]
    flow=np.zeros_like(heat)
    relative=np.zeros(len(window))
    coldest=np.zeros(len(window))
    for ctrl,idx in zip(policy.ahu_controllers,policy.groups):
        pos=(commands[:,[z['damper_idx'] for z in ctrl['zones']]].astype(float)+1)/2
        pressure=np.maximum(.1,(commands[:,ctrl['pressure_idx']].astype(float)+1)/2)
        flow[:,idx]=np.maximum(.1,pos)*np.sqrt(pressure[:,None])*switches[:,ctrl['run_discrete_idx'],None]
        relative[idx]=debt[-1,idx]-np.median(debt[-1,idx])
        coldest[idx]=debt[-1,idx].max()-debt[-1,idx]
    holding=(abs(temp[1:]-temp[:-1])<.10)&(heat>0)
    cols=[window-temp[-1],temp[-1]-temp[-13],window-oat[-1],np.full(len(window),age/12.)]
    for length in (12,72,288):
        cols.extend((debt[-length:].mean(0),heat[-length:].mean(0)))
    cols.extend((np.mean(holding[-72:]*heat[-72:],axis=0),flow[-72:].mean(0),
                 relative,coldest,np.full(len(window),oat[-72:].mean()),np.full(len(window),oat.min())))
    return np.column_stack(cols)


def recovery_prediction(model, features):
    # sklearn's tree prediction casts features to float32 prior to comparison.
    x=features.astype(np.float32)
    result=np.full(len(x),model['init'],dtype=float)
    for tree in model['trees']:
        node=np.zeros(len(x),int)
        for _ in range(2):
            active=tree['left'][node]>=0
            nodes=node[active]
            if len(nodes):
                left=x[np.flatnonzero(active),tree['feature'][nodes]]<=tree['threshold'][nodes]
                node[active]=np.where(left,tree['left'][nodes],tree['right'][nodes])
        result+=.05*tree['value'][node]
    return np.maximum(result,0.)


class SelectiveRecoveryPolicy(TimedVacantFloorPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,recovery_model,**options):
        self.recovery_model={'init':float(recovery_model['init']),'trees':[
            {k:np.asarray(v) for k,v in tree.items()} for tree in recovery_model['trees']]}
        self.enable_recovery=True
        super().__init__(building_meta_data,action_spec,config,**options)
        self.recovery_lower_idx=[z['lo_idx'] for z in self.zones]

    def reset(self):
        super().reset()
        self.saved_obs=deque(maxlen=289)
        self.saved_actions=deque(maxlen=288)
        self.saved_discrete=deque(maxlen=288)
        self.recovery_phase=None
        self.last_closing=None
        self.recovery_window=None
        self.prior_mode=None
        self.risk_origins={}
        self.risk_step=0
        self.risk_changes=0
        self.risk_issues=[]
        self.current_issue=None

    def get_action(self,obs):
        self.saved_obs.append(np.asarray(obs).copy())
        tick=int(np.rint(np.arctan2(obs[self.hod_sin_idx],obs[self.hod_cos_idx])*288/(2*np.pi)))%288
        mode=bool(obs[self.comfort_now_idx]>.5)
        if mode and self.prior_mode is False:
            self.recovery_phase=tick
        if mode and self.prior_mode is True and all(i is not None for i in self.recovery_lower_idx):
            self.recovery_window=np.asarray(obs)[self.recovery_lower_idx].astype(float)
        if not mode and self.prior_mode is True:
            self.last_closing=self.risk_step
        if mode or not self.enable_recovery or (self.current_issue is not None and self.risk_step-self.current_issue>=24):
            self.risk_origins.clear()
            self.current_issue=None
        if (self.enable_recovery and not mode and len(self.saved_actions)==288 and self.recovery_phase is not None
                and (self.recovery_phase-tick)%288==24 and self.recovery_window is not None and self.last_closing is not None
                and obs[self.ahu_controllers[0]['oat_idx']]<np.median(self.recovery_window)-4):
            offset=(self.recovery_phase/12-self.morning_start_hour+12)%24-12
            dow=int(np.rint((np.arctan2(obs[self.dow_sin_idx],obs[self.dow_cos_idx])%(2*np.pi))*7/(2*np.pi)))%7
            if (dow+int(np.floor((tick/12-offset+2)/24)))%7<5:
                x=recovery_features(self,np.stack(self.saved_obs),np.stack(self.saved_actions),np.stack(self.saved_discrete),
                                    self.recovery_window,self.risk_step-self.last_closing)
                risk=recovery_prediction(self.recovery_model,x)
                quota=len(risk)//4
                selected=risk>=.5
                if selected.sum()>quota:
                    level=np.sort(risk)[-quota] if quota else np.inf
                    selected=risk>=level
                    if selected.sum()>quota:
                        selected=risk>level
                self.current_issue=self.risk_step
                self.risk_issues.append((self.risk_step,int(selected.sum()),float(risk.max())))
                for j in np.flatnonzero(selected):
                    initial=float(obs[self.t_indices[j]])*self._zone_std+self._zone_mean
                    final=float(self.recovery_window[j])+self.comfort_margin
                    if initial<final:
                        self.risk_origins[self.zones[j]['vav_id']]=(initial,final)
        self.prior_mode=mode
        cmd=super().get_action(obs)
        self.saved_actions.append(cmd['continuous_action'].copy())
        self.saved_discrete.append(cmd['discrete_action'].copy())
        self.risk_step+=1
        return cmd

    def _zone_sensor_band(self,obs,zone,lo,hi):
        lower,upper=super()._zone_sensor_band(obs,zone,lo,hi)
        values=self.risk_origins.get(zone['vav_id'])
        if values is not None and self.preparing and not self.observed_vacant:
            initial,final=values
            # Aim at opening, preserving the parent's unoccupied 0.1 K margin.
            target=final+(initial-final)*np.clip(self.remaining_hours/2.,0.,1.)-.1
            if target>lower:
                lower=target
                self.risk_changes+=1
        return lower,upper
