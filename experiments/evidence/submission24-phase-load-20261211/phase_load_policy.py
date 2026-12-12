"""Bù tải theo giai đoạn, học từ cảm biến đã đến của các buổi trước.

This source is appended to the self-contained notebook 23 controller. Each
forecast is scored only when its delayed temperature arrives two calls later.
The forecast excludes this compensator but uses the command actually issued,
so learning does not subtract away its own correction on the next day.
"""
from collections import deque
import numpy as np


class PhaseCalibratedThermalPolicy(SubmissionThermalPolicy):
    def __init__(self, *args, phase_load_compensation=True, **options):
        self.phase_load_compensation = bool(phase_load_compensation)
        super().__init__(*args, **options)

    def reset(self):
        super().reset()
        self.phase_load_history = {}
        self.phase_load_pending = deque(maxlen=2)
        self.phase_load_tick = 0
        self.phase_previous_mode = False
        self.phase_session_gap = 0
        self.phase_current_mode = False
        self.phase_issue_key = None
        self.phase_raw_free = None
        self.phase_correction = None
        self.phase_load_zone_calls = 0
        self.phase_load_matured_calls = 0
        self.phase_raw_squared_error = 0.
        self.phase_corrected_squared_error = 0.

    def _presence_gap(self):
        if self.last_presence is None:
            return 0
        return 2 if self.risk_step - self.last_presence >= 432 else 1

    def _update(self, temperature):
        if len(self.phase_load_pending) == 2:
            packet = self.phase_load_pending[0]
            if packet['key'] is not None:
                # The room sensor reports the previous interval's start.
                assert self.phase_load_tick - packet['tick'] == 2
                error = temperature - packet['raw_prediction']
                sample = np.clip(error * packet['factor'], -2., 2.)
                self.phase_load_history.setdefault(
                    packet['key'], deque(maxlen=3)).append(sample.copy())
                used = np.abs(packet['correction']) > 1.e-8
                if np.any(used):
                    corrected = error - packet['correction'] / packet['factor']
                    self.phase_raw_squared_error += float(np.square(error[used]).sum())
                    self.phase_corrected_squared_error += float(np.square(corrected[used]).sum())
                    self.phase_load_matured_calls += int(used.sum())
        now, free = super()._update(temperature)
        self.phase_raw_free = free.copy()
        return now, free

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        key = None
        if self.preparing:
            steps = int(np.rint(self.remaining_hours * 12.))
            if 1 <= steps <= 36:
                key = ('preparation', steps, self._presence_gap())
        elif (self.phase_current_mode and not self.observed_vacant
              and 3 <= self.startup_session_steps <= 36):
            # The first two calls retain notebook 23's opening correction.
            key = ('opening', self.startup_session_steps, self.phase_session_gap)
        if key is not None:
            self.phase_issue_key = key
            history = self.phase_load_history.get(key, ())
            if self.phase_load_compensation and len(history) >= 2:
                samples = np.asarray(history)
                center = np.median(samples, axis=0)
                spread = np.median(np.abs(samples - center), axis=0)
                # Shrink noisy estimates and keep a substantial zero prior.
                # No per-building parameters or offline labels are required.
                reliability = np.abs(center) / (np.abs(center) + spread + .005)
                estimate = center * reliability * (len(history) / (len(history) + 1.))
                correction = np.clip(estimate[inds], -1., 1.)
                self.phase_correction[inds] = correction
                self.phase_load_zone_calls += int((np.abs(correction) > 1.e-8).sum())
                free = free + correction
        return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float)
        mode = bool(obs[self.comfort_now_idx] > .5)
        if mode and not self.phase_previous_mode:
            self.phase_session_gap = self._presence_gap()
        self.phase_current_mode = mode
        self.phase_issue_key = None
        self.phase_correction = np.zeros(len(self.zones))
        command = super().get_action(obs)
        now = self.diagnostic['now']
        g, supply, coil = self._physical(command, obs, now)
        b = self.theta[:, 1] / 1000.
        factor = 1. + b * g
        raw_prediction = (self.phase_raw_free + b * (coil + g * supply)) / factor
        self.phase_load_pending.append(dict(
            tick=self.phase_load_tick, key=self.phase_issue_key,
            raw_prediction=raw_prediction.copy(), factor=factor.copy(),
            correction=self.phase_correction.copy()))
        self.phase_load_tick += 1
        self.phase_previous_mode = mode
        return command


CANDIDATE_TAG = 'phase_load_v2_20261211'


def make_policy(metadata, action_spec=None, **overrides):
    return PhaseCalibratedThermalPolicy(
        metadata, action_spec, FROZEN_CONFIG, recovery_model=RECOVERY_MODEL,
        **dict(FROZEN_OPTIONS, **overrides))
