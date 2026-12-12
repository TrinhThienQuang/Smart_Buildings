"""Causal zone-load identification and inverse air/water allocation.

The room sensor reports the start of the previous simulation interval. Model
updates therefore pair an observed temperature change with the action TWO
calls ago. No simulator objects, scenario identifiers or future weather enter
this controller. Only NumPy and the participant-facing metadata are required.
"""
from __future__ import annotations

from collections import deque
import numpy as np

from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantPolicy


class ThermalLoadPolicy(AdaptivePlantPolicy):
    name = 'thermal_load'

    def __init__(self, building_meta_data, action_spec, config=None, variant='load_v2'):
        self.variant = variant
        super().__init__(building_meta_data, action_spec, config)
        self.zones = [z for c in self.ahu_controllers for z in c['zones']]
        self.t_indices = np.array([z['temp_idx'] for z in self.zones])
        self.groups = []
        start = 0
        for ctrl in self.ahu_controllers:
            self.groups.append(np.arange(start, start+len(ctrl['zones'])))
            start += len(ctrl['zones'])
        self.tw_idx = self._name_to_idx.get('hws_supply_water_temperature_sensor')
        self.reset()

    def reset(self):
        super().reset()
        n = sum(len(c['zones']) for c in self.ahu_controllers)
        self.theta = np.tile([.55, .35, 0.], (n, 1))
        self.covariance = np.tile(np.diag([.1, 1., .002]), (n, 1, 1))
        self.history = deque(maxlen=2)
        self.previous_temperature = None
        self.previous_delta = None
        self.previous_q = None
        self.model_updates = 0
        self.diagnostic = {}

    def _physical(self, action, obs_at_action, start_temperature):
        """Infer supply/coil duty from a past command and causal telemetry.

        q(T_end) = coil + conductance * (supply - T_end).
        Airflow and coil constants are the public equipment equations, not a
        lookup of hidden per-building thermal properties.
        """
        n = len(self.zones)
        g, supply, coil = np.zeros(n), np.zeros(n), np.zeros(n)
        a, d = action['continuous_action'], action['discrete_action']
        tw = float(obs_at_action[self.tw_idx]) if self.tw_idx is not None else 310.
        wp = max(0., 10*(float(a[self.water_pressure_idx])+1)) if self.water_pressure_idx is not None else 20.
        if not d[self.water_discrete_idx]: wp = 0.
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if not d[ctrl['run_discrete_idx']] or not len(inds): continue
            dampers = np.maximum(.1, (a[[z['damper_idx'] for z in ctrl['zones']]].astype(float)+1)/2)
            pressure = max(200., 1000*(float(a[ctrl['pressure_idx']])+1))
            flow = 2*dampers*np.sqrt(pressure/2000)
            if flow.sum() > 20: flow *= 20/flow.sum()
            recirc = min(.7, (float(a[ctrl['recirc_idx']])+1)/2)
            oat = float(obs_at_action[ctrl['oat_idx']])
            mixed = recirc*np.dot(flow, start_temperature[inds])/max(flow.sum(), 1e-8)+(1-recirc)*oat
            ts = min(295+10*float(a[ctrl['temp_idx']]), mixed)
            g[inds] = 1206*flow
            supply[inds] = ts
            valve = (a[[z['reheat_idx'] for z in ctrl['zones']]].astype(float)+1)/2
            water_duty = 125.4*valve*np.sqrt(wp)*(tw-ts)
            limit = g[inds]*max(0., min(tw, 308.15)-ts)
            coil[inds] = np.minimum(np.maximum(water_duty, 0.), limit)
        return g, supply, coil

    def _update(self, temperature):
        delta = None if self.previous_temperature is None else temperature-self.previous_temperature
        observed_q = None
        if len(self.history) == 2:
            old_action, old_obs = self.history[0]
            g, ts, coil = self._physical(old_action, old_obs, self.previous_temperature)
            observed_q = coil+g*(ts-temperature)
            if self.previous_q is not None and self.previous_delta is not None:
                phi = np.column_stack((self.previous_delta, (observed_q-self.previous_q)/1000,
                                       np.ones(len(temperature))))
                pphi = np.einsum('nij,nj->ni', self.covariance, phi)
                gain = pphi/(.998+np.einsum('ni,ni->n', phi, pphi))[:, None]
                residual = np.clip(delta-np.einsum('ni,ni->n', self.theta, phi), -2., 2.)
                self.theta += gain*residual[:, None]
                self.theta[:, 0] = np.clip(self.theta[:, 0], .05, .9)
                self.theta[:, 1] = np.clip(self.theta[:, 1], .03, 3.)
                self.theta[:, 2] = np.clip(self.theta[:, 2], -.15, .15)
                self.covariance = (self.covariance-np.einsum('ni,nj->nij', gain, pphi))/.998
                self.model_updates += 1
        aa, bb, cc = self.theta.T
        if delta is None: delta = np.zeros_like(temperature)
        if self.history and observed_q is not None:
            action, previous_obs = self.history[-1]
            g, ts, coil = self._physical(action, previous_obs, temperature)
            now = (temperature+aa*delta+bb*(coil+g*ts-observed_q)/1000+cc)/(1+bb*g/1000)
            last_q = coil+g*(ts-now)
            free = now+aa*(now-temperature)-bb*last_q/1000+cc
        else:
            now = temperature.copy()
            free = temperature.copy()
        self.previous_delta = delta.copy()
        self.previous_q = None if observed_q is None else observed_q.copy()
        self.previous_temperature = temperature.copy()
        return now, np.clip(free, temperature-10, temperature+10)

    @staticmethod
    def _cost(pred, lo, hi, electricity=0., heat=0.):
        deviation = np.maximum(lo-pred, 0.)+np.maximum(pred-hi, 0.)
        return float((deviation+np.maximum(deviation-5, 0.)**2/5).sum()
                     +electricity/6000+heat/10000)

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        b = self.theta[inds, 1]/1000
        target = np.clip(free, lower, upper)
        request = (target-free)/b
        best = (self._cost(free, lower, upper), None)
        for setpoint in (285., 288., 291., 294., 297., 305.):
            # Estimate return mixing; a second pass uses the chosen zone flows.
            flow = np.full(len(inds), .0632455532)
            recirc = .7
            for _ in range(2):
                ret = float(np.dot(flow, now)/max(flow.sum(), 1e-8))
                mixed = recirc*ret+(1-recirc)*oat
                ts = min(setpoint, mixed)
                # Use free cooling when it attains the requested supply with
                # less compressor work, respecting the 70% recirculation cap.
                if oat < ret and oat <= setpoint < .7*ret+.3*oat:
                    recirc = float(np.clip((setpoint-oat)/(ret-oat), 0., .7))
                    mixed = recirc*ret+(1-recirc)*oat
                    ts = min(setpoint, mixed)
                heat_gap = max(0.5, min(tw, 308.15)-float(np.max(lower)))
                heat_flow = np.maximum(request, 0)/(1206*heat_gap)
                if self.variant != 'load_v1':
                    # Heat rises with flow only until the water-limited coil
                    # ceases to reach discharge temperature. Beyond that peak,
                    # more cold outside air REDUCES net zone heating.
                    water_max = 125.4*np.sqrt(20)*max(tw-ts, 0.)
                    peak_flow = water_max/(1206*max(min(tw, 308.15)-ts, .1))
                    heat_flow = np.minimum(heat_flow, peak_flow)
                cool_gap = np.maximum(upper-ts, .1)
                cool_flow = np.maximum(-request, 0)/(1206*cool_gap)
                wanted = np.maximum(heat_flow, cool_flow)
                pressure = float(np.clip(2000*(wanted.max(initial=0)/2)**2, 200, 2000))
                maximum = 2*np.sqrt(pressure/2000)
                flow = np.clip(wanted, .1*maximum, maximum)
            g = 1206*flow
            # Only reheat when unheated supply would violate the lower band.
            coil = np.maximum((lower-free)/b+g*(lower-ts), 0.)
            coil_cap = np.minimum(125.4*np.sqrt(20)*max(tw-ts, 0),
                                  g*max(min(tw, 308.15)-ts, 0))
            coil = np.minimum(coil, coil_cap)
            pred = (free+b*(coil+g*ts))/(1+b*g)
            fan = flow.sum()*pressure*(2-recirc)/.9
            cooling = max(mixed-ts, 0)*g.sum()/3.
            cost = self._cost(pred, lower, upper, fan+cooling, coil.sum())
            if cost < best[0]:
                valve = coil/max(125.4*np.sqrt(20)*max(tw-ts, 0), 1e-8)
                best = (cost, (setpoint, pressure, recirc, flow/maximum, valve, pred))
        return best[1]

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float)
        if not np.isfinite(obs).all(): raise ValueError('Nonfinite observation')
        temperature = obs[self.t_indices]*self._zone_std+self._zone_mean
        now, free = self._update(temperature)
        sl, sh, comfort, soon = self._effective_schedule_band(obs)
        bands = []
        for zone in self.zones:
            lo, hi = self._zone_sensor_band(obs, zone, sl, sh)
            if not comfort and soon: lo, hi = max(lo, sl), min(hi, sh)
            margin = .25 if comfort or soon else .1
            bands.append((lo+margin, hi-margin))
        bands = np.asarray(bands)
        a = np.full(self.n_continuous, -1., np.float32)
        d = np.zeros(self.n_discrete, np.int32)
        for j in self.recirculation_indices: a[j] = 1.
        tw = float(obs[self.tw_idx]) if self.tw_idx is not None else 310.
        need_water = False
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if not len(inds): continue
            result = self._allocate(ctrl, inds, now[inds], free[inds], bands[inds, 0], bands[inds, 1],
                                    tw, float(obs[ctrl['oat_idx']]))
            if result is None: continue
            setpoint, pressure, recirc, damper, valve, pred = result
            d[ctrl['run_discrete_idx']] = 1
            a[ctrl['temp_idx']] = (setpoint-295)/10
            a[ctrl['pressure_idx']] = pressure/1000-1
            a[ctrl['recirc_idx']] = 2*recirc-1
            a[[z['damper_idx'] for z in ctrl['zones']]] = 2*damper-1
            a[[z['reheat_idx'] for z in ctrl['zones']]] = 2*valve-1
            need_water |= bool(np.max(valve, initial=0) > 1e-6)
        if self.water_temp_idx is not None: a[self.water_temp_idx] = -1.
        if self.water_pressure_idx is not None: a[self.water_pressure_idx] = 1. if need_water else -1.
        d[self.water_discrete_idx] = int(need_water)
        action = {'continuous_action': np.clip(a, -1, 1), 'discrete_action': d}
        self.history.append(({k: v.copy() for k, v in action.items()}, obs.copy()))
        self.diagnostic = {'now': now, 'free': free, 'theta': self.theta.copy()}
        return action
