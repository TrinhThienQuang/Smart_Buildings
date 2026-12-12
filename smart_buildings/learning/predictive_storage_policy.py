"""Experimental causal selection of cooling preparation profiles.

The ordinary aligned inverse controller executes every action. At most twice
per workday, compare its future operation under six preparation profiles in
our identified thermal model. Future weather and occupancy are forecasts
from past telemetry, never simulator data. Cold-weather planning is disabled.
"""
from __future__ import annotations
import copy
import time
import numpy as np
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
from smart_buildings.learning.bounded_mass_observer import BoundedMassObserver
from smart_buildings.learning.historical_forcing_forecast import HistoricalForcingForecast


class PredictiveStoragePolicy(AlignedBandPolicy):
    # Public default tariff/carbon data from the official energy-cost classes.
    electricity_prices = np.array([16.] * 6 + [18.] * 6 + [20.] * 7 + [16.] * 5)
    electricity_carbon = np.array([88.19666493,87.79190866,87.87607686,87.83054163,
        88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,
        101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,
        102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,
        89.76552213,88.99950995])
    profiles = ('baseline', 'coast', 'hold_low', 'hold_mid', 'hold_late', 'ramp_long')

    def __init__(self, building_meta_data, action_spec, config=None, *, planning=True,
                 planning_warmup_steps=2016, planning_min_gain=.10, planning_cpu_seconds=12.,
                 **options):
        self.planning = bool(planning)
        self.planning_warmup_steps = int(planning_warmup_steps)
        self.planning_min_gain = float(planning_min_gain)
        self.planning_cpu_seconds = float(planning_cpu_seconds)
        self.model_inputs = (building_meta_data, action_spec, config)
        super().__init__(building_meta_data, action_spec, config, **options)
        self.base_recovery_hours = self.recovery_hours
        self.base_storage_k = self.storage_k

    def reset(self):
        super().reset()
        self.slow_observer = None
        self.forcing_forecast = None
        self.simulating = False
        self.executed_calls = 0
        self.preparation_profile = 'baseline'
        self.planning_round = 0
        self.planning_records = []
        self.planner_cpu_s = 0.
        self.baseline_first_action = None
        self.profile_first_actions = {}
        self.planning_first_action_checks = 0

    def get_action(self, obs):
        if self.simulating:
            return super().get_action(obs)
        self.current_obs = np.asarray(obs, dtype=float)
        if self.planning:
            if self.forcing_forecast is None:
                self.forcing_forecast = HistoricalForcingForecast(self.model_inputs[0],
                    [c['oat_idx'] for c in self.ahu_controllers], self.tw_idx)
            self.forcing_forecast.update(self.current_obs)
        action = super().get_action(obs)
        if self.planning_records and self.planning_records[-1].get('call') == self.executed_calls:
            mode = self.planning_records[-1]['selected']
            predicted = self.profile_first_actions[mode]
            if any(not np.array_equal(action[key], predicted[key]) for key in action):
                raise ValueError('Planning rollout first action differs from the executing controller')
            self.planning_first_action_checks += 1
        self.executed_calls += 1
        return action

    def _update(self, temperature):
        now, free = super()._update(temperature)
        self.current_now, self.current_free = now.copy(), free.copy()
        if self.planning and not self.simulating:
            if self.slow_observer is None:
                self.slow_observer = BoundedMassObserver(*self.model_inputs, variant='load_v2')
            self.slow_observer.history = self.history
            self.slow_observer.current_observation = self.current_obs
            self.slow_observer._update(temperature)
        return now, free

    def _profile_band(self, obs):
        mode = self.preparation_profile
        self.recovery_hours = {'coast': 1., 'hold_low': 4., 'hold_mid': 4.,
                               'hold_late': 2., 'ramp_long': 6.}.get(mode, self.base_recovery_hours)
        self.storage_k = self.base_storage_k if mode in ('baseline', 'ramp_long') else 0.
        return super()._effective_schedule_band(obs)

    def _effective_schedule_band(self, obs):
        hour = float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) % (2. * np.pi)) * 24. / (2. * np.pi)
        remaining = None if self.opening_phase is None else (self.opening_phase - hour) % 24.
        comfortable = bool(obs[self.comfort_now_idx] > .5)
        if comfortable or (remaining is not None and remaining > 6. + 1e-5):
            self.preparation_profile = 'baseline'
            self.planning_round = 0
        result = self._profile_band(obs)
        if (not self.planning or self.simulating or comfortable or remaining is None
            or self.executed_calls < self.planning_warmup_steps
            or not self.forcing_forecast.ready or not 1. < remaining <= 6. + 1e-5):
            return result
        trigger = self.planning_round == 0 or (self.planning_round == 1 and remaining <= 3. + 1e-5)
        warm = min(self.outside_history) > float(self.comfort_temp_window[0]) + 1.
        opens = self.forcing_forecast.predict(int(round(remaining * 12.)))['comfort'][-1]
        if trigger and warm and opens:
            chosen, record = self._choose_profile(obs, remaining)
            self.planning_records.append(record)
            self.planning_round += 1
            if chosen != self.preparation_profile:
                self.preparation_profile = chosen
                self.zone_recovery.clear()
                self.storage_targets.clear()
                result = self._profile_band(obs)
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if self.preparing and self.preparation_profile in ('hold_low', 'hold_mid', 'hold_late'):
            window = self.observed_windows[True].get(zone['vav_id'], self.comfort_temp_window)
            depth = 1.5 if self.preparation_profile == 'hold_mid' else .5
            target = min(float(window[1]) - self.comfort_margin, float(window[0]) + depth)
            zhi = target + .1
        return zlo, zhi

    def _choose_profile(self, obs, remaining):
        work_hours = (self.evening_start_hour - self.morning_start_hour) % 24.
        horizon = min(288, int(round((remaining + work_hours + 1.) * 12.)))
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

    def _energy_coefficients(self, hour, day):
        i = int(hour) % 24
        price = self.electricity_prices[i] if day < 5 else 16.
        ep = price / 100. / 1000. / 3600.
        # Absolute month is not an input: use the mean published gas price.
        gp = 7.55 / (293.07107 * 3.6e6)
        ec = self.electricity_carbon[i] / 1e6 / 3600.
        gc = 53.12 / (293.07107 * 3.6e6)
        emax, gmax = 80000. * len(self.groups), 205000. * len(self.groups)
        return (.2 * ep / (ep * emax + gp * gmax) + .2 * ec / (ec * emax + gc * gmax),
                .2 * gp / (ep * emax + gp * gmax) + .2 * gc / (ec * emax + gc * gmax))

    def _electricity(self, action, now, outside, supply, g):
        a, d = action['continuous_action'], action['discrete_action']
        fan, cooling = 0., 0.
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if not d[ctrl['run_discrete_idx']]:
                continue
            flow = g[inds] / 1206.
            recirc = min(.7, (float(a[ctrl['recirc_idx']]) + 1.) / 2.)
            pressure = max(200., 1000. * (float(a[ctrl['pressure_idx']]) + 1.))
            mixed = recirc * np.dot(flow, now[inds]) / max(flow.sum(), 1e-8) + (1. - recirc) * outside[inds[0]]
            fan += flow.sum() * pressure * (2. - recirc) / .9
            cooling += float(np.sum(g[inds] * np.maximum(mixed - supply[inds], 0.))) / 3.5
        pump = 0.
        if d[self.water_discrete_idx]:
            pressure = max(0., 10. * (float(a[self.water_pressure_idx]) + 1.))
            valve = (a[self.valve_indices].astype(float) + 1.) / 2.
            flow = .108 * np.sqrt(pressure) * valve.sum() / 3600.
            pump = flow * pressure * 1e5 / .98
        return fan + cooling + pump

    def _rollout_profile(self, mode, obs, forecast):
        memo = {id(value): value for value in self.model_inputs if value is not None}
        memo[id(self.slow_observer)] = None
        memo[id(self.forcing_forecast)] = None
        shadow = copy.deepcopy(self, memo)
        shadow.simulating = True
        if mode != shadow.preparation_profile:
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
            weight = 1. - np.exp(-max(h - 2, 0) / 12.)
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
