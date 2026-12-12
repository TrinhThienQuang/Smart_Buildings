#!/usr/bin/env python3
"""Compare causal gain identification on all and preparation forecast windows.

Forecasts are replayed after actual commands and delayed targets arrive.
Unfiltered future inputs are never passed into either validator. This is a
model prescreen, not planning/reward qualification or a Public score.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assess_predictive_trials import episode, read, write, sha


def main():
    import numpy as np
    from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy
    from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver
    from smart_buildings.learning.gain_anchored_mass_observer import GainAnchoredMassObserver
    from smart_buildings.learning.historical_forcing_forecast import HistoricalForcingForecast
    from smart_buildings.learning.rolling_forecast_guard import OnlineThermalValidation
    from smart_buildings.learning.filtered_hybrid_forecast import filtered_hybrid_weight
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.protocol)
    used = {Path(__file__).resolve(), ROOT/'scripts/assess_predictive_trials.py',
            Path(inspect.getsourcefile(filtered_hybrid_weight)).resolve()}
    for cls in (FastThermalLoadPolicy, GainAnchoredMassObserver, HistoricalForcingForecast,
                OnlineThermalValidation):
        used.update(Path(inspect.getsourcefile(c)).resolve() for c in cls.__mro__ if c is not object)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in used}
    assert all(sha(ROOT/p) == digest for p, digest in protocol['sources'].items())
    rows = []
    for profile in protocol['profiles']:
        folder = ROOT/profile
        reference = read(folder/'summary.json')
        _, meta, observations, _ = episode(folder, reference['options'], protocol['steps'])
        with np.load(folder/'trajectory.npz', allow_pickle=False) as z:
            actions, discrete = z['actions'], z['discrete']
        fast = FastThermalLoadPolicy(meta['meta'], None, meta['config'])
        forcing = HistoricalForcingForecast(meta['meta'], [c['oat_idx'] for c in fast.ahu_controllers], fast.tw_idx)
        models = {'filtered': FilteredMassObserver(meta['meta'], None, meta['config']),
                  'anchored': GainAnchoredMassObserver(meta['meta'], None, meta['config'])}
        validators = {name: OnlineThermalValidation(fast, model, forcing,
                       calibration_start=protocol['calibration_start'], stride=protocol['stride'])
                      for name, model in models.items()}
        errors = {name: [] for name in models}
        for step, original in enumerate(observations):
            obs = original.astype(float)
            forcing.update(obs)
            measured = obs[fast.t_indices]*fast._zone_std+fast._zone_mean
            now, _ = fast._update(measured)
            for name, model in models.items():
                model.current_observation = obs
                model._update(measured)
                _, finished = validators[name].update(step, obs, now,
                                issue=step+37 <= len(actions))
                errors[name].extend(r for r in finished if r['origin'] >= protocol['scoring_start'])
            if step < len(actions):
                command = {'continuous_action': actions[step].copy(),
                           'discrete_action': discrete[step].copy()}
                for validator in validators.values():
                    validator.record_command(step, command)
                for model in (fast, *models.values()):
                    model.history.append((command, obs.copy()))
        metrics = {}
        for name, records in errors.items():
            metrics[name] = {}
            for h in (12, 36):
                metrics[name][str(h)] = {}
                for phase in ('all', 'preparation'):
                    selected = [r for r in records if r['horizon'] == h
                                and (phase == 'all' or r['phase'] == phase)]
                    a = np.asarray([r['error'] for r in selected])
                    metrics[name][str(h)][phase] = {'rmse_k': float(np.sqrt(np.mean(a*a))),
                        'absolute_error_p95_k': float(np.quantile(abs(a), .95)),
                        'worst_zone_p95_k': float(np.max(np.quantile(abs(a), .95, axis=0))),
                        'origins': len(selected)}
        gate = protocol['gate']
        passed, comparisons = True, {}
        for h in ('12', '36'):
            base, new = (metrics[name][h] for name in ('filtered', 'anchored'))
            prep_gain = 1-new['preparation']['rmse_k']/base['preparation']['rmse_k']
            global_regression = new['all']['rmse_k']/base['all']['rmse_k']-1
            comparisons[h] = {'preparation_rmse_reduction': prep_gain,
                               'global_relative_rmse_regression': global_regression}
            passed &= (prep_gain >= gate['minimum_preparation_rmse_reduction']
                       and global_regression <= gate['maximum_global_relative_rmse_regression']
                       and new['preparation']['absolute_error_p95_k'] <= gate['maximum_preparation_p95_k'][h]
                       and new['preparation']['worst_zone_p95_k'] <= gate['maximum_zone_preparation_p95_k'])
        row = {'pair': [meta['building'], meta['weather']], 'metrics': metrics,
               'comparisons': comparisons, 'passes_prescreen': bool(passed),
               'reference_trajectory_sha256': reference['trajectory_sha256']}
        rows.append(row)
        print(json.dumps(row), flush=True)
    assert all(sha(ROOT/p) == digest for p, digest in sources.items())
    write(args.output, {'scope': __doc__, 'sources': sources, 'rows': rows,
                       'passes_prescreen': all(r['passes_prescreen'] for r in rows),
                       'broader_model_and_guard_qualification_required': True,
                       'reward_improvement_proven': False, 'public_target_verified': False})


if __name__ == '__main__':
    main()
