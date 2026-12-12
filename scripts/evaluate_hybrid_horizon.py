#!/usr/bin/env python3
"""Offline conditional response under recorded future commands, weather and occupancy.

Those future forcing inputs are oracle data used only for this model audit.
Models are identified causally up to the sample time, then frozen throughout
the forecast. No future room temperature is fed back. This is not a deployed
forecast, a closed-loop policy test, or a competition score.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy
    from smart_buildings.learning.exchange_thermal_observer import ExchangeThermalObserver
    from smart_buildings.learning.bounded_mass_observer import BoundedMassObserver
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [Path(__file__).resolve(), ROOT / 'smart_buildings/learning/thermal_load_policy.py',
                         ROOT / 'smart_buildings/learning/exchange_thermal_observer.py', ROOT / 'smart_buildings/learning/bounded_mass_observer.py']}
    rows = []
    for folder in args.profiles:
        meta = json.loads((folder / 'metadata.json').read_text())
        models = {'legacy': FastThermalLoadPolicy(meta['meta'], None, meta['config'], variant='load_v2'),
                  'exchange': ExchangeThermalObserver(meta['meta'], None, meta['config'], variant='load_v2'),
                  'bounded': BoundedMassObserver(meta['meta'], None, meta['config'], variant='load_v2')}
        errors = {name: {h: [] for h in (1, 12, 36)} for name in models}
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as z:
            observations, actions, discrete = z['observations'], z['actions'], z['discrete']
        for step in range(len(actions) - 1):
            obs = observations[step].astype(float)
            for name, model in models.items():
                model.current_observation = obs
                measured = obs[model.t_indices] * model._zone_std + model._zone_mean
                now, _ = model._update(measured)
                if name == 'legacy':
                    legacy_now = now.copy()
                if step >= 2016 and step % 24 == 0 and step + 37 < len(observations):
                    if name == 'bounded':
                        now = legacy_now.copy()
                    command, command_obs = model.history[-1]
                    g, supply, coil = model._physical(command, command_obs, measured)
                    q = coil + g * (supply - now)
                    temperature, delta = now.copy(), now - measured
                    parameters = (model.theta if name == 'legacy' else model.model_parameters if name == 'exchange' else model.mass_parameters).copy()
                    mass = (model.mass_temperature + model.mass_rate * (now - model.mass_temperature)) if name == 'bounded' else None
                    for h in range(1, 37):
                        i = step + h - 1
                        forcing = observations[i].astype(float)
                        command = {'continuous_action': actions[i], 'discrete_action': discrete[i]}
                        g, supply, coil = model._physical(command, forcing, temperature)
                        if name == 'legacy':
                            a, b, c = parameters.T
                            end = (temperature + a * delta + b * (coil + g * supply - q) / 1000. + c) / (1. + b * g / 1000.)
                        elif name == 'exchange':
                            end = model.transition(parameters, temperature, delta, q, g, supply, coil, model.outside(forcing))
                        else:
                            schedule, people = model.forcing_gains(forcing)
                            end = model.transition(parameters, temperature, mass, g, supply, coil, model.outside(forcing), schedule, people)
                            mass += model.mass_rate * (end - mass)
                        delta = end - temperature
                        temperature = end
                        q = coil + g * (supply - end)
                        if h in errors[name]:
                            truth = observations[step + h + 1, model.t_indices].astype(float) * model._zone_std + model._zone_mean
                            errors[name][h].append(temperature - truth)
                model.history.append(({'continuous_action': actions[step].copy(),
                                       'discrete_action': discrete[step].copy()}, obs.copy()))
        errors['hybrid'] = {}
        for h in (1, 12, 36):
            weight = 1. - np.exp(-max(h - 2, 0) / 12.)
            errors['hybrid'][h] = ((1. - weight) * np.asarray(errors['legacy'][h])
                                   + weight * np.asarray(errors['bounded'][h]))
        metrics = {}
        for name, horizons in errors.items():
            metrics[name] = {}
            for horizon, values in horizons.items():
                a = np.asarray(values)
                metrics[name][str(horizon)] = {'rmse_k': float(np.sqrt(np.mean(a * a))),
                                             'absolute_error_p95_k': float(np.quantile(abs(a), .95)),
                                             'samples': len(values)}
        row = {'pair': [meta['building'], meta['weather']], 'metrics': metrics}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if any(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest for path, digest in sources.items()):
        raise ValueError('Used source changed during model audit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'scope': __doc__, 'horizon_steps': [1, 12, 36],
                                     'sampling_interval_steps': 24, 'warmup_steps': 2016,
                                     'hybrid_weight': '1-exp(-max(horizon_steps-2,0)/12); air state initialized from causal legacy now estimate',
                                     'oracle_forcing_includes': ['future commands', 'outside temperature', 'water temperature', 'comfort flag', 'global occupant count'],
                                     'sources': sources, 'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()
