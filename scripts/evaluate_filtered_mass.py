#!/usr/bin/env python3
"""Audit causal latent-state correction under prescribed future forcing.

Future commands/weather/counts are oracle interventions for this offline
diagnostic only. No future room temperature enters fitting or forecasts.
The observer cannot issue actions and this is not a reward evaluation.
"""
import argparse
import hashlib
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
    from smart_buildings.learning.bounded_mass_observer import BoundedMassObserver
    from smart_buildings.learning.filtered_mass_observer import FilteredMassObserver
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.protocol)
    used = {Path(__file__).resolve(), ROOT/'scripts/assess_predictive_trials.py'}
    used.update(Path(inspect.getsourcefile(c)).resolve()
                for c in FilteredMassObserver.__mro__ if c is not object)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in used}
    for name, digest in protocol['sources'].items():
        assert sha(ROOT/name) == digest, name
    rows = []
    for profile in protocol['profiles']:
        folder = ROOT/profile
        reference = read(folder/'summary.json')
        _, meta, observations, _ = episode(folder, reference['options'], protocol['steps'])
        with np.load(folder/'trajectory.npz', allow_pickle=False) as z:
            actions, discrete = z['actions'], z['discrete']
        models = {'bounded': BoundedMassObserver(meta['meta'], None, meta['config']),
                  'filtered': FilteredMassObserver(meta['meta'], None, meta['config'])}
        horizons = protocol['horizon_steps']
        errors = {name: {h: [] for h in horizons} for name in models}
        corrections = []
        for step in range(len(actions)-1):
            obs = observations[step].astype(float)
            for name, model in models.items():
                model.current_observation = obs
                temperature = obs[model.t_indices]*model._zone_std+model._zone_mean
                now, _ = model._update(temperature)
                if name == 'filtered':
                    corrections.append(model.last_mass_correction.copy())
                if (step >= protocol['warmup_steps']
                        and step % protocol['sampling_interval_steps'] == 0
                        and step+max(horizons)+1 < len(observations)):
                    predicted, mass = now.copy(), model.forecast_mass.copy()
                    parameters = model.mass_parameters.copy()
                    for h in range(1, max(horizons)+1):
                        i = step+h-1
                        forcing = observations[i].astype(float)
                        command = {'continuous_action': actions[i], 'discrete_action': discrete[i]}
                        g, supply, coil = model._physical(command, forcing, predicted)
                        schedule, people = model.forcing_gains(forcing)
                        predicted = model.transition(parameters, predicted, mass, g, supply, coil,
                                                     model.outside(forcing), schedule, people)
                        mass += model.mass_rate*(predicted-mass)
                        if h in horizons:
                            truth = (observations[step+h+1, model.t_indices].astype(float)
                                     * model._zone_std + model._zone_mean)
                            errors[name][h].append(predicted-truth)
                model.history.append(({'continuous_action': actions[step].copy(),
                                       'discrete_action': discrete[step].copy()}, obs.copy()))
        metrics = {}
        for name, data in errors.items():
            metrics[name] = {}
            for h, values in data.items():
                a = np.asarray(values)
                assert np.isfinite(a).all() and len(a) > 0
                metrics[name][str(h)] = {'rmse_k': float(np.sqrt(np.mean(a*a))),
                                         'absolute_error_p95_k': float(np.quantile(abs(a), .95)),
                                         'samples': len(a)}
        row = {'pair': [meta['building'], meta['weather']], 'metrics': metrics,
               'mean_absolute_mass_correction_k': float(np.mean(abs(np.asarray(corrections)))),
               'reference_trajectory_sha256': reference['trajectory_sha256']}
        rows.append(row)
        print(json.dumps(row), flush=True)
    assessment = {}
    for h in protocol['horizon_steps']:
        base = np.array([r['metrics']['bounded'][str(h)]['rmse_k'] for r in rows])
        new = np.array([r['metrics']['filtered'][str(h)]['rmse_k'] for r in rows])
        assessment[str(h)] = {'mean_rmse_reduction': float(1-new.mean()/base.mean()),
                               'worst_pair_relative_regression': float(np.max(new/base-1))}
    gate = protocol['gate']
    passed = (all(assessment[str(h)]['mean_rmse_reduction'] >= gate['minimum_mean_rmse_reduction']
                  for h in gate['improvement_horizons'])
              and all(v['worst_pair_relative_regression'] <= gate['maximum_pair_relative_regression']
                      for v in assessment.values()))
    assert all(sha(ROOT/name) == digest for name, digest in sources.items())
    write(args.output, {'scope': __doc__, 'sources': sources, 'rows': rows,
                        'assessment': assessment, 'passes_model_gate': passed,
                        'public_target_verified': False})
    print(json.dumps({'assessment': assessment, 'passes_model_gate': passed}), flush=True)


if __name__ == '__main__':
    main()
