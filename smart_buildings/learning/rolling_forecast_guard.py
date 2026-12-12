"""Empirical forecast qualification from already matured conditional errors.

Frozen old models are replayed only after the actual commands have happened.
Weather/count/schedule forecasts stay frozen at their original issue time.
The delayed room sensor becomes a target one call after the forecast horizon.
This guard does not issue actions or claim statistical coverage guarantees.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from smart_buildings.learning.filtered_hybrid_forecast import filtered_hybrid_weight
from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver


class RollingForecastGuard:
    def __init__(self, zones, *, horizons=(12, 36), history=32, minimum_samples=12,
                 margin_k=.05, limits_k=(.6, 1.1)):
        self.zones = int(zones)
        self.horizons = tuple(horizons)
        self.minimum_samples = int(minimum_samples)
        self.margin_k = float(margin_k)
        self.limits = dict(zip(self.horizons, limits_k))
        self.errors = {phase: {h: deque(maxlen=history) for h in self.horizons}
                       for phase in ('preparation', 'other')}
        self.last_observation_step = -1

    def observe(self, *, now_step, origin_step, horizon, phase, error):
        if now_step < origin_step+horizon+1:
            raise ValueError('Delayed room target has not arrived')
        if now_step < self.last_observation_step:
            raise ValueError('Observations must be chronological')
        error = np.asarray(error, dtype=float)
        if error.shape != (self.zones,) or not np.isfinite(error).all():
            raise ValueError('Invalid conditional forecast error')
        self.errors[phase][horizon].append(np.abs(error).copy())
        self.last_observation_step = now_step

    def decision(self, phase):
        radii, counts = {}, {}
        for h, history in self.errors[phase].items():
            counts[h] = len(history)
            if len(history) >= self.minimum_samples:
                radii[h] = np.quantile(np.asarray(history), .95, axis=0) + self.margin_k
        eligible = (len(radii) == len(self.horizons)
                    and all(np.max(radii[h]) <= self.limits[h] for h in radii))
        return {'phase': phase, 'eligible': bool(eligible), 'counts': counts,
                'radii': {h: r.copy() for h, r in radii.items()}}


@dataclass
class ForecastSnapshot:
    origin: int
    obs: np.ndarray
    now: np.ndarray
    delta: np.ndarray
    q: np.ndarray
    theta: np.ndarray
    mass: np.ndarray
    mass_parameters: np.ndarray
    mass_rate: float
    forcing: dict
    decision: dict


class OnlineThermalValidation:
    def __init__(self, fast, slow, forecaster, *, calibration_start=1440, stride=12):
        self.fast, self.slow, self.forecaster = fast, slow, forecaster
        self.calibration_start, self.stride = int(calibration_start), int(stride)
        self.guard = RollingForecastGuard(len(fast.zones))
        self.commands = {}
        self.pending = []
        self.last_step = -1

    @staticmethod
    def phase(forecast):
        opens = bool(np.any(forecast['comfort'][1:25]))
        return 'preparation' if not forecast['comfort'][0] and opens else 'other'

    def record_command(self, step, command):
        if step != self.last_step or step in self.commands:
            raise ValueError('Only the current actual command can be recorded')
        self.commands[step] = {key: value.copy() for key, value in command.items()}

    def _capture(self, step, obs, now):
        forecast = self.forecaster.predict(max(self.guard.horizons))
        measured = obs[self.fast.t_indices]*self.fast._zone_std+self.fast._zone_mean
        command, previous_obs = self.fast.history[-1]
        g, supply, coil = self.fast._physical(command, previous_obs, measured)
        q = coil+g*(supply-now)
        mass = self.slow.mass_temperature+self.slow.mass_rate*(now-self.slow.mass_temperature)
        return ForecastSnapshot(step, obs.copy(), now.copy(), (now-measured).copy(), q.copy(),
                                self.fast.theta.copy(), mass.copy(),
                                self.slow.mass_parameters.copy(), self.slow.mass_rate,
                                forecast, self.guard.decision(self.phase(forecast)))

    def replay(self, snapshot, horizon, *, parts=False):
        fast_t, mass_t = snapshot.now.copy(), snapshot.now.copy()
        mass, delta, q = snapshot.mass.copy(), snapshot.delta.copy(), snapshot.q.copy()
        a, b, c = snapshot.theta.T
        for h in range(1, horizon+1):
            # Commands after this interval are neither indexed nor available
            # to a replay at its earliest sensor-maturity time.
            command = self.commands[snapshot.origin+h-1]
            forcing = self.forecaster.apply(snapshot.obs, snapshot.forcing, h-1)
            g, supply, coil = self.fast._physical(command, forcing, fast_t)
            end = (fast_t+a*delta+b*(coil+g*supply-q)/1000.+c)/(1.+b*g/1000.)
            delta, fast_t = end-fast_t, end
            q = coil+g*(supply-end)
            g, supply, coil = self.slow._physical(command, forcing, mass_t)
            schedule, people = self.slow.forcing_gains(forcing)
            mass_t = FilteredMassObserver.transition(snapshot.mass_parameters, mass_t, mass,
                         g, supply, coil, self.slow.outside(forcing), schedule, people)
            mass += snapshot.mass_rate*(mass_t-mass)
        weight = filtered_hybrid_weight(horizon)
        mixed = (1.-weight)*fast_t+weight*mass_t
        return {'legacy': fast_t, 'hybrid': mixed} if parts else mixed

    def update(self, step, obs, now, *, issue=True):
        if step != self.last_step+1:
            raise ValueError('Validation needs every consecutive participant observation')
        if step and step-1 not in self.commands:
            raise ValueError('Missing actual previous command')
        self.last_step = step
        truth = obs[self.fast.t_indices]*self.fast._zone_std+self.fast._zone_mean
        matured = []
        for snapshot in self.pending:
            horizon = step-snapshot.origin-1
            if horizon in self.guard.horizons:
                predictions = self.replay(snapshot, horizon, parts=True)
                prediction = predictions['hybrid']
                error = prediction-truth
                phase = snapshot.decision['phase']
                self.guard.observe(now_step=step, origin_step=snapshot.origin,
                                   horizon=horizon, phase=phase, error=error)
                matured.append({'origin': snapshot.origin, 'horizon': horizon,
                                'phase': phase, 'error': error.copy(),
                                'legacy_error': predictions['legacy']-truth,
                                'eligible': snapshot.decision['eligible'],
                                'radius': snapshot.decision['radii'].get(horizon)})
        self.pending = [s for s in self.pending if step-s.origin-1 < max(self.guard.horizons)]
        issued = None
        if (issue and step >= self.calibration_start and step%self.stride == 0
                and self.forecaster.ready):
            issued = self._capture(step, obs, now)
            self.pending.append(issued)
        oldest = step-max(self.guard.horizons)-2
        self.commands = {s: c for s, c in self.commands.items() if s >= oldest}
        return issued, matured
