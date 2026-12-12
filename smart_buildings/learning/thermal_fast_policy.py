"""Batch the six supply candidates without changing the reference controller.

The reference remains frozen for evaluation. This implementation must reproduce
every recorded action before it may be substituted in a submission.
"""
from __future__ import annotations
import numpy as np
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy


class FastThermalLoadPolicy(ThermalLoadPolicy):
    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        if self.variant=='load_v1':
            return super()._allocate(ctrl,inds,now,free,lower,upper,tw,oat)
        b=self.theta[inds,1]/1000
        target=np.clip(free,lower,upper)
        request=(target-free)/b
        setpoints=np.array([285.,288.,291.,294.,297.,305.])
        flow=np.full((6,len(inds)),.0632455532)
        recirc=np.full(6,.7)
        heat_gap=max(.5,min(tw,308.15)-float(np.max(lower)))
        for _ in range(2):
            # Preserve the reference's row-wise BLAS dot/reduction order.
            ret=np.array([float(np.dot(row,now)/max(row.sum(),1e-8)) for row in flow])
            mixed=recirc*ret+(1-recirc)*oat
            ts=np.minimum(setpoints,mixed)
            mask=(oat<ret)&(oat<=setpoints)&(setpoints<.7*ret+.3*oat)
            if np.any(mask):
                recirc[mask]=np.clip((setpoints[mask]-oat)/(ret[mask]-oat),0.,.7)
                mixed[mask]=recirc[mask]*ret[mask]+(1-recirc[mask])*oat
                ts[mask]=np.minimum(setpoints[mask],mixed[mask])
            heat_flow=np.maximum(request,0)/(1206*heat_gap)
            water_max=125.4*np.sqrt(20)*np.maximum(tw-ts,0.)
            peak_flow=water_max/(1206*np.maximum(min(tw,308.15)-ts,.1))
            heat_flow=np.minimum(heat_flow[None,:],peak_flow[:,None])
            cool_gap=np.maximum(upper[None,:]-ts[:,None],.1)
            cool_flow=np.maximum(-request,0)[None,:]/(1206*cool_gap)
            wanted=np.maximum(heat_flow,cool_flow)
            pressure=np.array([float(np.clip(2000*(row.max(initial=0)/2)**2,200,2000)) for row in wanted])
            maximum=2*np.sqrt(pressure/2000)
            flow=np.clip(wanted,.1*maximum[:,None],maximum[:,None])
        g=1206*flow
        coil=np.maximum((lower-free)[None,:]/b[None,:]+g*(lower[None,:]-ts[:,None]),0.)
        coil_cap=np.minimum(125.4*np.sqrt(20)*np.maximum(tw-ts,0)[:,None],
                            g*np.maximum(min(tw,308.15)-ts,0)[:,None])
        coil=np.minimum(coil,coil_cap)
        pred=(free[None,:]+b[None,:]*(coil+g*ts[:,None]))/(1+b[None,:]*g)
        fan=flow.sum(axis=1)*pressure*(2-recirc)/.9
        cooling=np.maximum(mixed-ts,0)*g.sum(axis=1)/3.
        deviation=np.maximum(lower[None,:]-pred,0.)+np.maximum(pred-upper[None,:],0.)
        costs=(deviation+np.maximum(deviation-5,0.)**2/5).sum(axis=1)+(fan+cooling)/6000+coil.sum(axis=1)/10000
        choice=int(np.argmin(np.r_[self._cost(free,lower,upper),costs]))-1
        if choice<0:return None
        valve=coil[choice]/max(125.4*np.sqrt(20)*max(tw-ts[choice],0),1e-8)
        return (float(setpoints[choice]),float(pressure[choice]),float(recirc[choice]),
                flow[choice]/maximum[choice],valve,pred[choice])
