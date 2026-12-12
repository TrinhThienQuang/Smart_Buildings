"""Forecast participant forcing from past observations only, without dates.

Outside temperature repeats yesterday's shape with today's measured offset.
Occupancy uses the median of previous working-day samples at the same clock
slot. The opening phase is learned from the public comfort flags. Water is
held at its currently observed value. These are forecasts, not future data.
"""
from __future__ import annotations
from collections import deque
import numpy as np


class HistoricalForcingForecast:
    def __init__(self, metadata, oat_indices, water_index):
        self.names = metadata['observation_field_names']
        self.index = {name: i for i, name in enumerate(self.names)}
        self.oat_indices = np.asarray(oat_indices, dtype=int)
        self.water_index = water_index
        self.count_index = self.index.get('num_occupants')
        self.now_index = self.index['comfort_mode_now']
        self.soon_index = self.index['comfort_mode_soon']
        self.morning_tick = int(round(float(metadata['morning_start_hour']) * 12))
        self.evening_tick = int(round(float(metadata['evening_start_hour']) * 12))
        self.records = deque(maxlen=2017)
        self.offset_tick = None
        self.previous_soon = False
        self.previous_now = None
        self.time_indices = {}
        for label in ['hod', 'dow']:
            for kind in ['sin', 'cos']:
                prefix = label + '_' + kind + '_'
                self.time_indices[(label, kind)] = np.array(sorted(
                    [i for i, name in enumerate(self.names) if name.startswith(prefix)],
                    key=lambda i: int(self.names[i].split('_')[-1])), dtype=int)

    @property
    def ready(self):
        return len(self.records) >= 289 and self.offset_tick is not None

    def update(self, obs):
        hour_angle = np.arctan2(obs[self.index['hod_sin_000']], obs[self.index['hod_cos_000']]) % (2. * np.pi)
        day_angle = np.arctan2(obs[self.index['dow_sin_000']], obs[self.index['dow_cos_000']]) % (2. * np.pi)
        tick = int(round(float(hour_angle) * 288. / (2. * np.pi))) % 288
        day = int(round(float(day_angle) * 7. / (2. * np.pi))) % 7
        now = bool(obs[self.now_index] > .5)
        soon = bool(obs[self.soon_index] > .5)
        if soon and not now and not self.previous_soon:
            self.offset_tick = ((tick + 12 - self.morning_tick + 144) % 288) - 144
        elif now and self.previous_now is False and self.offset_tick is None:
            self.offset_tick = ((tick - self.morning_tick + 144) % 288) - 144
        water = float(obs[self.water_index]) if self.water_index is not None else 310.
        count = max(0., float(obs[self.count_index])) if self.count_index is not None else 0.
        self.records.append(np.r_[np.asarray(obs[self.oat_indices], dtype=float), count, float(now),
                                   float(soon), tick, day, water])
        self.previous_now, self.previous_soon = now, soon

    def predict(self, horizon_steps):
        if not self.ready or not 0 <= horizon_steps <= 288:
            raise ValueError('Need a learned opening phase, one full day, and horizon<=24hours')
        history = np.asarray(self.records)
        g = len(self.oat_indices)
        count_col, now_col, soon_col, tick_col, day_col, water_col = range(g, g + 6)
        current = history[-1]
        steps = np.arange(horizon_steps + 1)
        unwrapped_tick = int(current[tick_col]) + steps
        tick = unwrapped_tick % 288
        utc_day = (int(current[day_col]) + unwrapped_tick // 288) % 7
        local_tick_total = unwrapped_tick - self.offset_tick
        local_day = (int(current[day_col]) + local_tick_total // 288) % 7
        local_tick = local_tick_total % 288
        comfort = (local_day < 5) & (local_tick >= self.morning_tick) & (local_tick < self.evening_tick)
        soon_total = local_tick_total + 12
        soon_day = (int(current[day_col]) + soon_total // 288) % 7
        soon_tick = soon_total % 288
        soon = (soon_day < 5) & (soon_tick >= self.morning_tick) & (soon_tick < self.evening_tick)
        previous_day = history[len(history) - 1 + steps - 288, :g]
        level_offset = current[:g] - history[len(history) - 289, :g]
        outside = previous_day + level_offset
        observed_counts = history[history[:, now_col] > .5, count_col]
        fallback = float(np.quantile(observed_counts, .9)) if len(observed_counts) else 0.
        profile = np.full(288, fallback)
        for slot in np.unique(tick):
            mask = (history[:, tick_col] == slot) & (history[:, now_col] > .5)
            if mask.any():
                profile[slot] = np.median(history[mask, count_col])
        occupants = np.where(comfort, profile[tick], 0.)
        outside[0] = current[:g]
        occupants[0] = current[count_col]
        comfort[0], soon[0] = bool(current[now_col]), bool(current[soon_col])
        return {'outside': outside, 'occupants': occupants, 'comfort': comfort, 'soon': soon,
                'hour': tick / 12., 'day': utc_day, 'water': np.full(len(steps), current[water_col])}

    def apply(self, current_obs, forecast, step):
        """Replace exogenous fields only; caller supplies virtual room sensors."""
        row = np.asarray(current_obs, dtype=float).copy()
        row[self.oat_indices] = forecast['outside'][step]
        if self.water_index is not None:
            row[self.water_index] = forecast['water'][step]
        if self.count_index is not None:
            row[self.count_index] = forecast['occupants'][step]
        row[self.now_index], row[self.soon_index] = forecast['comfort'][step], forecast['soon'][step]
        for label, rad in [('hod', forecast['hour'][step] * 2. * np.pi / 24.),
                           ('dow', forecast['day'][step] * 2. * np.pi / 7.)]:
            for kind, func in [('sin', np.sin), ('cos', np.cos)]:
                indices = self.time_indices[(label, kind)]
                row[indices] = func(rad + np.arange(len(indices)) / max(len(indices), 1) * 2. * np.pi)
        return row
