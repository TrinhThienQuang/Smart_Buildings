"""Thermal-load controller with explicit setback and water pressure reset.

Uses only participant metadata and causal observations. The submitted v2
controller is kept unchanged so all experiments have a stable comparator.
"""
from __future__ import annotations

import numpy as np
from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy


class EconomicThermalPolicy(FastThermalLoadPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 setback_k=0., pump_reset=True, full_precondition=False,
                 comfort_margin=.25, water_temperature=310., heat_charge_k=0.):
        self.setback_k = float(setback_k)
        self.pump_reset = bool(pump_reset)
        self.full_precondition = bool(full_precondition)
        self.comfort_margin = float(comfort_margin)
        self.water_temperature = float(water_temperature)
        self.heat_charge_k = float(heat_charge_k)
        super().__init__(building_meta_data, action_spec, config, variant='load_v2')
        self.valve_indices = np.array([z['reheat_idx'] for z in self.zones])

    def _effective_schedule_band(self, obs):
        lo, hi, comfort, soon = super()._effective_schedule_band(obs)
        if self.full_precondition and soon and not comfort:
            lo, hi = map(float, self.comfort_temp_window)
        return lo, hi, comfort, soon

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        comfort = bool(obs[self.comfort_now_idx] > .5)
        soon = bool(obs[self.comfort_soon_idx] > .5)
        # Retain the sensor's per-zone offsets; expand only the unoccupied band.
        if not comfort and not soon:
            zlo -= self.setback_k
            zhi += self.setback_k
        # Parent adds .25 K at occupied/preconditioned times.
        if comfort or soon:
            zlo += self.comfort_margin - .25
            zhi -= self.comfort_margin - .25
        return zlo, zhi

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        if self.heat_charge_k > 0 and oat < float(now.mean())-5:
            # A short burst can avoid repeatedly ventilating at minimum flow.
            # Charge only when heating would be needed now; never raise the
            # boiler setpoint as a consequence of individual pulses.
            if np.any(free < lower):
                lower = np.minimum(lower+self.heat_charge_k, upper-.1)
        return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)

    def get_action(self, obs):
        action = super().get_action(obs)
        action['continuous_action'][self.water_temp_idx] = (self.water_temperature-330.)/20.
        if self.pump_reset and action['discrete_action'][self.water_discrete_idx]:
            a = action['continuous_action']
            valve = np.clip((a[self.valve_indices].astype(float)+1)/2, 0., 1.)
            peak = float(valve.max(initial=0.))
            if peak > 1e-6:
                # Q_i = Kv_i sqrt(dP): scale all valves together so every
                # water flow stays constant while the most open valve is 1.
                # Shipped scenarios use zero header resistance.
                pressure = max(.001, 20.*peak**2)
                scale = np.sqrt(pressure/20.)
                a[self.valve_indices] = 2.*valve/scale-1.
                a[self.water_pressure_idx] = pressure/10.-1.
                # The observer must see the command actually sent to the plant.
        self.history[-1] = ({k:v.copy() for k,v in action.items()},
                            np.asarray(obs, dtype=float).copy())
        return action
