#!/usr/bin/env python3
"""Causal observer evaluation on recorded actual commands, not a new rollout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import deque

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy
    from smart_buildings.learning.exchange_thermal_observer import ExchangeThermalObserver
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    sources = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in [
        'smart_buildings/learning/exchange_thermal_observer.py',
        'smart_buildings/learning/thermal_load_policy.py', 'scripts/evaluate_exchange_observer.py']}
    for folder in args.profiles:
        m = json.loads((folder / 'metadata.json').read_text())
        legacy = FastThermalLoadPolicy(m['meta'], None, m['config'], variant='load_v2')
        exchange = ExchangeThermalObserver(m['meta'], None, m['config'], variant='load_v2')
        errors = {k: [] for k in ['legacy_now', 'legacy_end', 'exchange_now', 'exchange_end', 'causal_mix_now', 'causal_mix_end']}
        old_mse = np.full(len(legacy.zones), .0025)
        new_mse = old_mse.copy()
        past_predictions = deque(maxlen=2)
        selection_counts = []
        started = time.process_time()
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as x:
            observations, actions, discrete = x['observations'], x['actions'], x['discrete']
            for i in range(len(actions) - 1):
                obs = np.asarray(observations[i], dtype=float)
                temperature = obs[legacy.t_indices] * legacy._zone_std + legacy._zone_mean
                truth_now = observations[i + 1, legacy.t_indices].astype(float) * legacy._zone_std + legacy._zone_mean
                truth_end = observations[i + 2, legacy.t_indices].astype(float) * legacy._zone_std + legacy._zone_mean
                if len(past_predictions) == 2:
                    # Today's observed delayed sensor realizes the prediction
                    # made TWO calls ago. Future truth below is never used here.
                    old_past, new_past = past_predictions[0]
                    old_mse = .98 * old_mse + .02 * (temperature - old_past) ** 2
                    new_mse = .98 * new_mse + .02 * (temperature - new_past) ** 2
                choose_new = (i >= 288) & (new_mse < .9 * old_mse)
                selection_counts.append(int(choose_new.sum()))
                actual_command = {'continuous_action': actions[i].copy(), 'discrete_action': discrete[i].copy()}
                exchange.current_observation = obs
                forecasts = {}
                for name, observer in [('legacy', legacy), ('exchange', exchange)]:
                    now, free = observer._update(temperature)
                    g, ts, coil = observer._physical(actual_command, obs, now)
                    b = observer.theta[:, 1] / 1000.
                    predicted = (free + b * (coil + g * ts)) / (1. + b * g)
                    errors[name + '_now'].append(now - truth_now)
                    errors[name + '_end'].append(predicted - truth_end)
                    forecasts[name] = (now, free, b.copy(), predicted)
                    # Feed the real command, never this observer's proposed
                    # action or a future temperature, into identification.
                    observer.history.append(({k: v.copy() for k, v in actual_command.items()}, obs.copy()))
                old, new = forecasts['legacy'], forecasts['exchange']
                mixed_now = np.where(choose_new, new[0], old[0])
                mixed_free = np.where(choose_new, new[1], old[1])
                mixed_b = np.where(choose_new, new[2], old[2])
                g, ts, coil = legacy._physical(actual_command, obs, mixed_now)
                mixed_end = (mixed_free + mixed_b * (coil + g * ts)) / (1. + mixed_b * g)
                errors['causal_mix_now'].append(mixed_now - truth_now)
                errors['causal_mix_end'].append(mixed_end - truth_end)
                past_predictions.append((old[3].copy(), new[3].copy()))
        metrics = {}
        for key, values in errors.items():
            a = np.asarray(values)
            metrics[key] = {'rmse_k': float(np.sqrt(np.mean(a * a))),
                            'rmse_after_first_week_k': float(np.sqrt(np.mean(a[2016:] ** 2))),
                            'abs_error_quantiles_k': np.quantile(abs(a), [.5, .95, .99, .999]).tolist()}
        old, new = metrics['legacy_end']['rmse_after_first_week_k'], metrics['exchange_end']['rmse_after_first_week_k']
        row = {'profile': str(folder), 'steps': len(errors['legacy_end']), 'metrics': metrics,
               'end_rmse_reduction_after_first_week': 1. - new / old,
               'causal_mix_rmse_reduction_after_first_week': 1. - metrics['causal_mix_end']['rmse_after_first_week_k'] / old,
               'causal_mix_new_model_fraction': sum(selection_counts) / (len(selection_counts) * len(legacy.zones)),
               'final_exchange_parameter_medians': np.median(exchange.model_parameters, axis=0).tolist(),
               'cpu_s': time.process_time() - started}
        rows.append(row)
        print(json.dumps(row), flush=True)
    for name, digest in sources.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Observer source changed during evaluation')
    report = {'scope': 'Causal identification and prediction on actual recorded commands. Future sensors used only after prediction to measure error. Not a closed-loop score or Public result.',
              'parameter_order': ['delta_inertia', 'delta_hvac', 'persistent_hvac', 'outside_exchange', 'drift'],
              'sources': sources, 'rows': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
