#!/usr/bin/env python3
"""Model response under prescribed commands and causal exogenous forecasts.

Recorded future commands are a prescribed intervention for this offline model
audit, not information available to a deployed policy. All weather, occupancy,
schedule and water forecasts use only observations available at forecast time.
Future room temperatures are used only to score a completed forecast.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HORIZONS = (1, 12, 36, 72, 144, 216)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import numpy as np
    from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy
    from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver
    from smart_buildings.learning.historical_forcing_forecast import HistoricalForcingForecast
    from smart_buildings.learning.filtered_hybrid_forecast import filtered_hybrid_weight
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    used = {Path(__file__).resolve(), Path(inspect.getsourcefile(filtered_hybrid_weight)).resolve()}
    for cls in (FastThermalLoadPolicy, FilteredMassObserver, HistoricalForcingForecast):
        used.update(Path(inspect.getsourcefile(c)).resolve() for c in cls.__mro__ if c is not object)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in used}
    rows = []
    for folder in args.profiles:
        meta = json.loads((folder / 'metadata.json').read_text())
        summary = json.loads((folder / 'summary.json').read_text())
        assert sha(folder / 'metadata.json') == summary['metadata_sha256']
        assert sha(folder / 'trajectory.npz') == summary['trajectory_sha256']
        old = FastThermalLoadPolicy(meta['meta'], None, meta['config'], variant='load_v2')
        slow = FilteredMassObserver(meta['meta'], None, meta['config'], variant='load_v2')
        oat_indices = [c['oat_idx'] for c in old.ahu_controllers]
        forecaster = HistoricalForcingForecast(meta['meta'], oat_indices, old.tw_idx)
        errors = {name: {h: [] for h in HORIZONS} for name in ['legacy', 'filtered', 'hybrid_filtered']}
        warm = {h: [] for h in HORIZONS}
        exogenous = {h: [] for h in HORIZONS}
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as z:
            observations, actions, discrete = z['observations'], z['actions'], z['discrete']
        for step in range(len(actions) - 1):
            obs = observations[step].astype(float)
            forecaster.update(obs)
            measured = obs[old.t_indices] * old._zone_std + old._zone_mean
            old_now, _ = old._update(measured)
            slow.current_observation = obs
            slow._update(measured)
            if step >= 2016 and step % 24 == 0 and step + 37 < len(observations):
                horizon = 216 if step % 96 == 0 and step + 217 < len(observations) else 36
                forecast = forecaster.predict(horizon)
                is_warm = bool(np.min(np.asarray(forecaster.records)[-288:, :len(oat_indices)]) > float(meta['meta']['comfort_temp_window'][0]) + 1.)
                legacy_t, mass_t = old_now.copy(), old_now.copy()
                mass = slow.mass_temperature + slow.mass_rate * (old_now - slow.mass_temperature)
                delta = old_now - measured
                a, b, c = old.theta.copy().T
                parameters = slow.mass_parameters.copy()
                previous_command, previous_obs = old.history[-1]
                g, supply, coil = old._physical(previous_command, previous_obs, measured)
                q = coil + g * (supply - old_now)
                for h in range(1, horizon + 1):
                    i = step + h - 1
                    forcing = forecaster.apply(obs, forecast, h - 1)
                    command = {'continuous_action': actions[i], 'discrete_action': discrete[i]}
                    g, supply, coil = old._physical(command, forcing, legacy_t)
                    end = (legacy_t + a * delta + b * (coil + g * supply - q) / 1000. + c) / (1. + b * g / 1000.)
                    delta = end - legacy_t
                    legacy_t = end
                    q = coil + g * (supply - end)
                    g, supply, coil = slow._physical(command, forcing, mass_t)
                    schedule, people = slow.forcing_gains(forcing)
                    mass_t = slow.transition(parameters, mass_t, mass, g, supply, coil,
                                             slow.outside(forcing), schedule, people)
                    mass += slow.mass_rate * (mass_t - mass)
                    if h in HORIZONS:
                        weight = filtered_hybrid_weight(h)
                        mixed = (1. - weight) * legacy_t + weight * mass_t
                        truth = observations[step + h + 1, old.t_indices].astype(float) * old._zone_std + old._zone_mean
                        for name, prediction in [('legacy', legacy_t), ('filtered', mass_t), ('hybrid_filtered', mixed)]:
                            errors[name][h].append(prediction - truth)
                        warm[h].append(is_warm)
                        actual = observations[step + h]
                        exogenous[h].append([float(np.mean((forecast['outside'][h] - actual[oat_indices]) ** 2)),
                                             float(forecast['comfort'][h] != (actual[old.comfort_now_idx] > .5)),
                                             float(forecast['occupants'][h] - actual[forecaster.count_index]) if forecaster.count_index is not None else 0.])
            command = {'continuous_action': actions[step].copy(), 'discrete_action': discrete[step].copy()}
            for model in (old, slow):
                model.history.append((command, obs.copy()))
        metrics = {}
        for name, horizons in errors.items():
            metrics[name] = {}
            for h, values in horizons.items():
                values = np.asarray(values)
                mask = np.asarray(warm[h])
                def summarize(v):
                    return {'rmse_k': float(np.sqrt(np.mean(v * v))),
                            'absolute_error_p95_k': float(np.quantile(abs(v), .95)), 'samples': len(v)} if len(v) else None
                metrics[name][str(h)] = {'all': summarize(values), 'warm_only': summarize(values[mask])}
        forcing_metrics = {}
        for h, values in exogenous.items():
            values = np.asarray(values)
            forcing_metrics[str(h)] = {'weather_rmse_k': float(np.sqrt(values[:, 0].mean())),
                                       'comfort_flag_mismatch_fraction': float(values[:, 1].mean()),
                                       'occupancy_raw_sensor_mae': float(abs(values[:, 2]).mean())}
        row = {'pair': [meta['building'], meta['weather']], 'metrics': metrics,
               'forcing_metrics': forcing_metrics, 'reference_trajectory_sha256': summary['trajectory_sha256']}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if any(sha(ROOT / path) != digest for path, digest in sources.items()):
        raise ValueError('Used source changed during model audit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'scope': __doc__, 'sources': sources, 'rows': rows,
                                     'warm_eligibility': 'Past24h minimum outside temperature above comfort lower bound+1K',
                                     'short_sampling_steps': 24, 'long_sampling_steps': 96}, indent=2) + '\n')


if __name__ == '__main__':
    main()
