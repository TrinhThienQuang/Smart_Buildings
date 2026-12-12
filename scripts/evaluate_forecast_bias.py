#!/usr/bin/env python3
"""Evaluate causal bias correction using recorded v22 commands; not a rollout."""
import argparse
from collections import deque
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [Path(__file__).resolve(), ROOT / 'smart_buildings/learning/thermal_load_policy.py']}
    for folder in args.profiles:
        meta = json.loads((folder / 'metadata.json').read_text())
        policy = FastThermalLoadPolicy(meta['meta'], None, meta['config'], variant='load_v2')
        rates = [.02, .1, .25]
        bias = np.zeros((3, len(policy.zones)))
        queue = deque(maxlen=2)
        mse = np.full((4, len(policy.zones)), .0025)
        errors = {name: [] for name in ['raw', 'bias02', 'bias10', 'bias25', 'select02', 'select10', 'select25']}
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as z:
            observations, actions, discrete = z['observations'], z['actions'], z['discrete']
        for step in range(len(actions) - 1):
            obs = observations[step].astype(float)
            temperature = obs[policy.t_indices] * policy._zone_std + policy._zone_mean
            if len(queue) == 2:
                realized_error = temperature - queue[0]
                mse = .98 * mse + .02 * realized_error ** 2
                bias = (1. - np.asarray(rates)[:, None]) * bias + np.asarray(rates)[:, None] * realized_error[0]
                np.clip(bias, -.5, .5, out=bias)
            now, free = policy._update(temperature)
            command = {'continuous_action': actions[step].copy(), 'discrete_action': discrete[step].copy()}
            b = policy.theta[:, 1] / 1000.
            forecasts = []
            for j in range(4):
                correction = 0. if step < 288 or j == 0 else bias[j - 1]
                g, supply, coil = policy._physical(command, obs, now + .5 * correction)
                forecasts.append((free + correction + b * (coil + g * supply)) / (1. + b * g))
            queue.append(np.asarray(forecasts))
            truth = observations[step + 2, policy.t_indices].astype(float) * policy._zone_std + policy._zone_mean
            for j, name in enumerate(['raw', 'bias02', 'bias10', 'bias25']):
                errors[name].append(forecasts[j] - truth)
            for j, name in enumerate(['select02', 'select10', 'select25'], start=1):
                selected = (step >= 288) & (mse[j] < .9 * mse[0])
                errors[name].append(np.where(selected, forecasts[j], forecasts[0]) - truth)
            policy.history.append((command, obs.copy()))
        metrics = {name: float(np.sqrt(np.mean(np.asarray(values)[2016:] ** 2))) for name, values in errors.items()}
        row = {'pair': [meta['building'], meta['weather']], 'rmse_after_week_k': metrics,
               'relative_rmse_reduction': {name: 1. - value / metrics['raw'] for name, value in metrics.items()}}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if any(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != digest for p, digest in sources.items()):
        raise ValueError('Forecast evaluator sources changed')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'scope': 'Forecast-only on actual v22 commands; future sensors used only to measure error after prediction',
                                     'sources': sources, 'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()
