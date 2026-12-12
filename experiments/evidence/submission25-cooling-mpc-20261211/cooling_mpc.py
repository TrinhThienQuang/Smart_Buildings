"""Compare actual two-stage allocations before batching shared AHU cooling.

The previous fixed cooling pulse ignored the next baseline action. Here both
baseline and proposal get their own next-step allocation, with the same model,
bands and equipment costs. No off action is forced on the following call.
"""
import numpy as np


class CoolingMPCPolicy(PhaseCalibratedThermalPolicy):
    def __init__(self, *args, cooling_mpc=True, **options):
        self.cooling_mpc = bool(cooling_mpc)
        super().__init__(*args, **options)

    def reset(self):
        super().reset()
        self.cooling_mpc_attempts = 0
        self.cooling_mpc_choices = 0
        self.cooling_mpc_projected_credit = 0.

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        baseline = super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if (not self.cooling_mpc or baseline is None or self.preparing
                or self.observed_vacant or not self.phase_current_mode
                or self.startup_session_steps <= 36 or np.any(baseline[4] > 1.e-6)):
            return baseline
        # Do not pay for cooling beyond a known schedule boundary.
        if self.opening_phase is None:
            return baseline
        obs = self.history[-1][1] if self.history else None
        if obs is not None:
            hour = float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) % (2*np.pi)) * 24/(2*np.pi)
            close = (self.opening_phase + self.evening_start_hour-self.morning_start_hour) % 24
            if (close-hour) % 24 <= .25:
                return baseline
        a = self.theta[inds, 0]
        b = self.theta[inds, 1] / 1000.
        c = self.theta[inds, 2]
        first_cost, first = self._physical_solution(baseline, b, now, free, lower, upper, tw, oat)
        free_second = free + a*(first-now) + c
        if np.all(free_second <= upper):
            return baseline
        # In the difference ARX, a first-step temperature T1 followed by zero
        # HVAC gives T2 = free + a*(T1-now) + c. Invert that equation.
        target = np.minimum(upper, now+(upper-.03-free-c)/a)
        if np.any(target < lower+.15) or not np.any(target < upper-.01):
            return baseline
        self.cooling_mpc_attempts += 1
        pulse = super()._allocate(ctrl, inds, now, free, lower, target, tw, oat)
        if pulse is None or np.any(pulse[4] > 1.e-6):
            return baseline
        pulse_cost, pulse_first = self._physical_solution(pulse, b, now, free, lower, upper, tw, oat)
        pulse_free_second = free+a*(pulse_first-now)+c
        if (np.any(pulse_first < lower-.01) or np.any(pulse_first > upper+.01)
                or np.any(pulse_free_second < lower-.01)
                or np.any(pulse_free_second > upper+.01)):
            return baseline
        base_next = super()._allocate(ctrl, inds, first, free_second, lower, upper, tw, oat)
        pulse_next = super()._allocate(ctrl, inds, pulse_first, pulse_free_second, lower, upper, tw, oat)
        if pulse_next is not None:
            return baseline
        next_cost, _ = self._physical_solution(base_next, b, first, free_second, lower, upper, tw, oat)
        off_cost, _ = self._physical_solution(None, b, pulse_first, pulse_free_second, lower, upper, tw, oat)
        baseline_cost = first_cost+next_cost
        proposal_cost = pulse_cost+off_cost
        # Require a useful projected benefit, rather than selecting on ties.
        if proposal_cost < baseline_cost*.95-.01:
            self.cooling_mpc_choices += 1
            self.cooling_mpc_projected_credit += baseline_cost-proposal_cost
            return pulse
        return baseline


def make_policy(metadata, action_spec=None, **overrides):
    return CoolingMPCPolicy(metadata, action_spec, FROZEN_CONFIG,
                            recovery_model=RECOVERY_MODEL,
                            **dict(FROZEN_OPTIONS, **overrides))
