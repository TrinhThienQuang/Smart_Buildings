"""Use each VAV's observable maximum airflow instead of assuming 2 m3/s.

The shipped 2m3/s, <=10-zone groups follow the original allocation exactly.
Other capacities use the same inverse thermal equations and physical limits.
"""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.stored_cooling_policy import StoredCoolingPolicy


class CapacityAwareThermalPolicy(StoredCoolingPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,**options):
        super().__init__(building_meta_data,action_spec,config,**options)
        self.capacity_indices=[self._name_to_idx.get(z['vav_id']+'_supply_air_flowrate_setpoint') for z in self.zones]
        norm=building_meta_data['observation_normalization_metadata'].get('supply_air_flowrate_setpoint',{})
        self.capacity_mean=float(norm.get('sample_mean',0.))
        self.capacity_std=float(norm.get('sample_std',1.))
        self.current_capacities=np.full(len(self.zones),2.)

    def _capacities(self,obs):
        return np.array([2. if i is None else max(0.,float(obs[i])*self.capacity_std+self.capacity_mean)
                         for i in self.capacity_indices])

    def get_action(self,obs):
        self.current_capacities=self._capacities(obs)
        return super().get_action(obs)

    def _physical(self,action,obs_at_action,start_temperature):
        capacities=self._capacities(obs_at_action)
        if np.all(capacities==2.):return super()._physical(action,obs_at_action,start_temperature)
        n=len(self.zones);g=np.zeros(n);supply=np.zeros(n);coil=np.zeros(n)
        a,d=action['continuous_action'],action['discrete_action']
        tw=float(obs_at_action[self.tw_idx]) if self.tw_idx is not None else 310.
        wp=max(0.,10*(float(a[self.water_pressure_idx])+1)) if self.water_pressure_idx is not None else 20.
        if not d[self.water_discrete_idx]:wp=0.
        for ctrl,inds in zip(self.ahu_controllers,self.groups):
            if not d[ctrl['run_discrete_idx']] or not len(inds):continue
            dampers=np.maximum(.1,(a[[z['damper_idx'] for z in ctrl['zones']]].astype(float)+1)/2)
            pressure=max(200.,1000*(float(a[ctrl['pressure_idx']])+1))
            flow=capacities[inds]*dampers*np.sqrt(pressure/2000)
            if flow.sum()>20:flow*=20/flow.sum()
            recirc=min(.7,(float(a[ctrl['recirc_idx']])+1)/2)
            mixed=recirc*np.dot(flow,start_temperature[inds])/max(flow.sum(),1e-8)+(1-recirc)*float(obs_at_action[ctrl['oat_idx']])
            ts=min(295+10*float(a[ctrl['temp_idx']]),mixed)
            g[inds]=1206*flow;supply[inds]=ts
            valve=(a[[z['reheat_idx'] for z in ctrl['zones']]].astype(float)+1)/2
            duty=125.4*valve*np.sqrt(wp)*(tw-ts)
            coil[inds]=np.minimum(np.maximum(duty,0.),g[inds]*max(0.,min(tw,308.15)-ts))
        return g,supply,coil

    def _allocate(self,ctrl,inds,now,free,lower,upper,tw,oat):
        capacity=self.current_capacities[inds]
        if np.all(capacity==2.) and len(inds)<=10:
            return super()._allocate(ctrl,inds,now,free,lower,upper,tw,oat)
        b=self.theta[inds,1]/1000;request=(np.clip(free,lower,upper)-free)/b
        setpoints=np.array([285.,288.,291.,294.,297.,305.])
        flow=np.maximum(capacity[None,:]*.1*np.sqrt(.1),1e-12)*np.ones((6,1))
        recirc=np.full(6,.7)
        for _ in range(2):
            ret=(flow*now[None,:]).sum(1)/np.maximum(flow.sum(1),1e-8)
            mixed=recirc*ret+(1-recirc)*oat;ts=np.minimum(setpoints,mixed)
            mask=(oat<ret)&(oat<=setpoints)&(setpoints<.7*ret+.3*oat)
            recirc[mask]=np.clip((setpoints[mask]-oat)/(ret[mask]-oat),0.,.7)
            mixed=recirc*ret+(1-recirc)*oat;ts=np.minimum(setpoints,mixed)
            heat=np.maximum(request,0)/(1206*max(.5,min(tw,308.15)-float(np.max(lower))))
            peak=125.4*np.sqrt(20)*np.maximum(tw-ts,0)/(1206*np.maximum(min(tw,308.15)-ts,.1))
            heat=np.minimum(heat[None,:],peak[:,None])
            cool=np.maximum(-request,0)[None,:]/(1206*np.maximum(upper[None,:]-ts[:,None],.1))
            wanted=np.maximum(heat,cool)
            ratios=np.divide(wanted,capacity[None,:],out=np.zeros_like(wanted),where=capacity[None,:]>0)
            pressure=np.clip(2000*ratios.max(1,initial=0)**2,200,2000)
            maximum=capacity[None,:]*np.sqrt(pressure[:,None]/2000)
            command_flow=np.clip(wanted,.1*maximum,maximum)
            flow=command_flow*np.minimum(1.,20/np.maximum(command_flow.sum(1),1e-8))[:,None]
        g=1206*flow
        coil=np.maximum((lower-free)[None,:]/b[None,:]+g*(lower[None,:]-ts[:,None]),0.)
        cap=np.minimum(125.4*np.sqrt(20)*np.maximum(tw-ts,0)[:,None],g*np.maximum(min(tw,308.15)-ts,0)[:,None])
        coil=np.minimum(coil,cap)
        pred=(free[None,:]+b[None,:]*(coil+g*ts[:,None]))/(1+b[None,:]*g)
        fan=flow.sum(1)*pressure*(2-recirc)/.9;cooling=np.maximum(mixed-ts,0)*g.sum(1)/3.
        costs=np.array([self._cost(pred[i],lower,upper,fan[i]+cooling[i],coil[i].sum()) for i in range(6)])
        chosen=int(np.argmin(np.r_[self._cost(free,lower,upper),costs]))-1
        if chosen<0:return None
        valve=coil[chosen]/max(125.4*np.sqrt(20)*max(tw-ts[chosen],0),1e-8)
        damper=np.divide(command_flow[chosen],maximum[chosen],out=np.zeros(len(inds)),where=maximum[chosen]>0)
        return float(setpoints[chosen]),float(pressure[chosen]),float(recirc[chosen]),damper,valve,pred[chosen]
