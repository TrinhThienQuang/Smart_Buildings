"""Prototype cold recovery with a three-hour planning horizon.

The fast aligned controller executes actions. Planning compares original
one-hour heating preparation against1.5h/2h heating trajectories. Only causal
participant data enter state fitting and weather/occupancy forecasts.
Requires model qualification before reward rollouts; unit tests do not prove
generalization or energy savings.
"""
from __future__ import annotations
import copy
import time
import numpy as np
from smart_buildings.learning.predictive_storage_policy import PredictiveStoragePolicy
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver
from smart_buildings.learning.filtered_hybrid_forecast import filtered_hybrid_weight


class ShortHorizonRecoveryPolicy(PredictiveStoragePolicy):
    profiles = ('baseline', 'heating1_5', 'heating2')

    def reset(self):
        super().reset()
        self.heating_trajectories = {}

    def _update(self, temperature):
        if self.planning and not self.simulating and self.slow_observer is None:
            self.slow_observer = FilteredMassObserver(*self.model_inputs, variant='load_v2')
        return super()._update(temperature)

    def _profile_band(self, obs):
        self.recovery_hours = self.base_recovery_hours
        self.storage_k = self.base_storage_k
        return AlignedBandPolicy._effective_schedule_band(self, obs)

    def _effective_schedule_band(self, obs):
        hour = float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) % (2.*np.pi))*24./(2.*np.pi)
        remaining = None if self.opening_phase is None else (self.opening_phase-hour)%24.
        comfortable = bool(obs[self.comfort_now_idx] > .5)
        if comfortable or (remaining is not None and remaining > 2.+1e-5):
            self.preparation_profile = 'baseline'
            self.planning_round = 0
            self.heating_trajectories.clear()
        result = self._profile_band(obs)
        if (not self.planning or self.simulating or comfortable or remaining is None
            or self.executed_calls < self.planning_warmup_steps
            or not self.forcing_forecast.ready or not .5 < remaining <= 2.+1e-5):
            return result
        trigger = self.planning_round == 0 or (self.planning_round == 1 and remaining <= 1.+1e-5)
        cold = (min(self.outside_history) < float(self.comfort_temp_window[0])-8.
                and np.min(self.current_now) < float(self.comfort_temp_window[0])-4.)
        opens = self.forcing_forecast.predict(int(round(remaining*12.)))['comfort'][-1]
        if trigger and cold and opens:
            chosen, record = self._choose_profile(obs, remaining)
            self.planning_records.append(record)
            self.planning_round += 1
            if chosen != self.preparation_profile:
                self.preparation_profile = chosen
                self.heating_trajectories.clear()
                self.zone_recovery.clear()
                self.storage_targets.clear()
                result = self._profile_band(obs)
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        comfort = bool(obs[self.comfort_now_idx] > .5)
        soon = bool(obs[self.comfort_soon_idx] > .5)
        if self.opening_phase is None and not comfort and not soon:
            # Keep the first unknown night at the v22 heating floor.
            zlo += max(0., self.setback_k-15.)
        duration = {'heating1_5': 1.5, 'heating2': 2.}.get(self.preparation_profile)
        if (duration is None or comfort or not self.preparing
                or self.remaining_hours > duration+1e-5 or self.observed_vacant):
            return zlo, zhi
        key = zone['vav_id']
        window = self.observed_windows[True].get(key, self.comfort_temp_window)
        final = float(window[0])+self.comfort_margin
        if key not in self.heating_trajectories:
            current = float(obs[zone['temp_idx']])*self._zone_std+self._zone_mean
            if current >= final:
                return zlo, zhi
            self.heating_trajectories[key] = (current, max(self.remaining_hours, 1./12.))
        initial, span = self.heating_trajectories[key]
        target = final+(initial-final)*float(np.clip(self.remaining_hours/span, 0., 1.))
        return target-.1, zhi

    def _choose_profile(self, obs, remaining):
        horizon = min(36, int(round((remaining + 1.) * 12.)))
        forecast = self.forcing_forecast.predict(horizon)
        started = time.process_time()
        results = {}
        self.profile_first_actions = {}
        for mode in self.profiles:
            if mode != 'baseline' and time.process_time() - started >= self.planning_cpu_seconds:
                break
            results[mode] = self._rollout_profile(mode, obs, forecast)
        elapsed = time.process_time() - started
        self.planner_cpu_s += elapsed
        baseline = results['baseline']
        chosen = 'baseline'
        for mode, result in results.items():
            if (np.isfinite(baseline['cost']) and np.isfinite(result['cost']) and result['cost'] < (1. - self.planning_min_gain) * baseline['cost']
                and result['comfort'] <= baseline['comfort'] + 1e-8
                and (chosen == 'baseline' or result['cost'] < results[chosen]['cost'])):
                chosen = mode
        logged = {mode: {key: value if np.isfinite(value) else None for key, value in result.items()}
                  for mode, result in results.items()}
        record = {'call': self.executed_calls, 'remaining_hours': remaining, 'selected': chosen,
                  'cpu_seconds': elapsed, 'horizon_steps': horizon, 'predicted': logged}
        return chosen, record


    def _rollout_profile(self, mode, obs, forecast):
        memo = {id(value): value for value in self.model_inputs if value is not None}
        memo[id(self.slow_observer)] = None
        memo[id(self.forcing_forecast)] = None
        shadow = copy.deepcopy(self, memo)
        shadow.simulating = True
        if mode != shadow.preparation_profile:
            shadow.heating_trajectories.clear()
            shadow.zone_recovery.clear()
            shadow.storage_targets.clear()
        shadow.preparation_profile = mode
        if shadow.outside_history:
            shadow.outside_history.pop()  # get_action will append this current sample once.
        shadow._update = lambda _temperature: (self.current_now.copy(), self.current_free.copy())
        fast_t, slow_t = self.current_now.copy(), self.current_now.copy()
        mixed_t = self.current_now.copy()
        mass = self.slow_observer.mass_temperature + self.slow_observer.mass_rate * (mixed_t - self.slow_observer.mass_temperature)
        parameters = self.slow_observer.mass_parameters.copy()
        a, b, c = self.theta.copy().T
        delta = mixed_t - self.previous_temperature
        previous_command, previous_obs = self.history[-1]
        g, supply, coil = self._physical(previous_command, previous_obs, self.previous_temperature)
        q = coil + g * (supply - fast_t)
        delayed_temperature = None
        total, comfort = 0., 0.
        comfort_windows = np.asarray([self.observed_windows[True].get(z['vav_id'], self.comfort_temp_window)
                                      for z in self.zones], dtype=float)
        horizon = len(forecast['hour']) - 1
        for j in range(horizon):
            row = np.asarray(obs, dtype=float).copy() if j == 0 else self.forcing_forecast.apply(obs, forecast, j)
            if j > 0:
                row[self.t_indices] = (delayed_temperature - self._zone_mean) / self._zone_std
                for zone in self.zones:
                    previous_mode = bool(forecast['comfort'][j - 1])
                    default = self.comfort_temp_window if previous_mode else self.eco_temp_window
                    window = self.observed_windows[previous_mode].get(zone['vav_id'], default)
                    if zone['lo_idx'] is not None: row[zone['lo_idx']] = window[0]
                    if zone['hi_idx'] is not None: row[zone['hi_idx']] = window[1]
                row = row.astype(np.float32)
            command = shadow.get_action(row)
            if j == 0:
                self.profile_first_actions[mode] = {k: v.copy() for k, v in command.items()}
                if mode == 'baseline':
                    self.baseline_first_action = {k: v.copy() for k, v in command.items()}
                shadow._update = lambda temperature: ThermalLoadPolicy._update(shadow, temperature)
            g, supply, coil = self._physical(command, row, mixed_t)
            outside = self.slow_observer.outside(row)
            power = self._electricity(command, mixed_t, outside, supply, g)
            next_fast = (fast_t + a * delta + b * (coil + g * supply - q) / 1000. + c) / (1. + b * g / 1000.)
            schedule, people = self.slow_observer.forcing_gains(row)
            next_slow = self.slow_observer.transition(parameters, slow_t, mass, g, supply, coil, outside, schedule, people)
            mass += self.slow_observer.mass_rate * (next_slow - mass)
            h = j + 1
            weight = filtered_hybrid_weight(h)
            next_mixed = (1. - weight) * next_fast + weight * next_slow
            if not np.isfinite(next_mixed).all() or np.any(next_mixed < 250.) or np.any(next_mixed > 340.):
                del shadow._update
                return {'cost': float('inf'), 'comfort': float('inf')}
            ce, cg = self._energy_coefficients(forecast['hour'][j], forecast['day'][j])
            total += ce * power + cg * float(coil.sum())
            if forecast['comfort'][j] and (forecast['occupants'][j] > 1e-8 or self.forcing_forecast.count_index is None):
                deviation = np.maximum(comfort_windows[:, 0] - next_mixed, 0.) + np.maximum(next_mixed - comfort_windows[:, 1], 0.)
                loss = .6 * float(np.mean(deviation + np.maximum(deviation - 5., 0.) ** 2 / 5.)) / 5.
                total += loss
                comfort += loss
            delayed_temperature = mixed_t.copy()
            mixed_t = next_mixed
            delta = next_fast - fast_t
            fast_t, slow_t = next_fast, next_slow
            q = coil + g * (supply - next_fast)
        del shadow._update
        return {'cost': float(total), 'comfort': float(comfort)}

