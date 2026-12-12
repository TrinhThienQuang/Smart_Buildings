#!/usr/bin/env python3
"""Bounded offline nonlinear vacancy test; privileged labels never enter features.

Reuses previously examined weather/geometry and chronological splits. This is
exploratory evidence, not an untouched holdout, deployment or reward experiment.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from assess_predictive_trials import read, write, sha, episode
from diagnose_zone_vacancy_signal import feature_history, calibrated_threshold, metrics
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


def augment_and_guard(features, count):
    """Spatial centering at t and arrival history t,t-1,t-2; no label inputs."""
    centered = features[:, :, 5:10]-np.median(features[:, :, 5:10], axis=1, keepdims=True)
    x = np.concatenate((features, centered), axis=-1)
    increase = np.r_[False, np.diff(count) > 1e-4]
    blocked = increase.copy()
    for lag in (1, 2):
        blocked[lag:] |= increase[:-lag]
    return x, ~blocked


def unpack(flat, widths):
    layers, offset = [], 0
    for n, m in zip(widths[:-1], widths[1:]):
        size = n*m
        w = flat[offset:offset+size].reshape(n, m)
        offset += size
        b = flat[offset:offset+m]
        offset += m
        layers.append((w, b))
    assert offset == len(flat)
    return layers


def loss_gradient(flat, x, y, widths, regularization):
    layers = unpack(flat, widths)
    activations = [x]
    for w, b in layers[:-1]:
        activations.append(np.tanh(activations[-1]@w+b))
    logits = (activations[-1]@layers[-1][0]+layers[-1][1]).ravel()
    value = np.mean(np.logaddexp(0., logits)-y*logits)
    value += regularization*sum(np.sum(w*w) for w, _ in layers)
    delta = ((expit(logits)-y)/len(y))[:, None]
    gradients = []
    for i in reversed(range(len(layers))):
        w, _ = layers[i]
        gradients.append((activations[i].T@delta+2*regularization*w, delta.sum(0)))
        if i:
            delta = (delta@w.T)*(1.-activations[i]**2)
    return float(value), np.concatenate([g.ravel() for pair in reversed(gradients) for g in pair])


def fit(x, y, settings):
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
    scaled = np.clip((x-mean)/std, -8., 8.)
    widths = [x.shape[1], *settings['hidden_widths'], 1]
    rng = np.random.default_rng(settings['seed'])
    initial = np.concatenate([g.ravel() for n, m in zip(widths[:-1], widths[1:])
                              for g in (rng.normal(0., np.sqrt(2./(n+m)), (n, m)), np.zeros(m))])
    result = minimize(loss_gradient, initial, args=(scaled, y, widths, settings['regularization']),
                      method='L-BFGS-B', jac=True,
                      options={'maxiter': settings['maxiter'], 'ftol': settings['ftol']})
    return {'mean': mean, 'std': std, 'flat': result.x, 'widths': widths}, {
        'converged': bool(result.success), 'message': str(result.message),
        'iterations': int(result.nit), 'function_evaluations': int(result.nfev),
        'loss': float(result.fun), 'gradient_infinity_norm': float(np.max(np.abs(result.jac)))}


def predict(model, x):
    z = np.clip((x-model['mean'])/model['std'], -8., 8.)
    layers = unpack(model['flat'], model['widths'])
    for w, b in layers[:-1]:
        z = np.tanh(z@w+b)
    return expit((z@layers[-1][0]+layers[-1][1]).ravel())


def load_records(protocol):
    records = []
    for diagnostic_folder in protocol['audits']:
        folder = ROOT/diagnostic_folder
        summary, audit = read(folder/'summary.json'), read(folder/'metadata.json')
        assert sha(folder/'diagnostics.npz') == summary['diagnostics_sha256']
        assert sha(folder/'metadata.json') == summary['metadata_sha256']
        assert summary['exact_observations_actions_rewards'] and summary['steps'] == 8640
        assert all(sha(ROOT/p) == h for p, h in audit['sources'].items())
        reference = Path(audit['reference_profile'])
        if not reference.is_absolute(): reference = ROOT/reference
        ref_summary = read(reference/'summary.json')
        _, meta, obs, _ = episode(reference, ref_summary['options'], 8640)
        assert ref_summary['trajectory_sha256'] == audit['reference_trajectory_sha256']
        policy = VacancyAwareThermalPolicy(meta['meta'], None, meta['config'], **meta['options'])
        assert audit['zone_order'] == [z['vav_id'].replace('VAV_', 'room_') for z in policy.zones]
        with np.load(folder/'diagnostics.npz', allow_pickle=False) as data:
            prediction = data['physical_prediction']
            b = data['controller_theta'][:, :, 1]
            # Read only for supervision/evaluation below, never passed to feature helpers.
            truth = data['zone_occupancy']
        x, count = feature_history(obs, prediction, b, policy.t_indices, policy.occupancy_index,
                                  (policy.hod_sin_idx, policy.hod_cos_idx), policy._zone_mean,
                                  policy._zone_std, policy.occupancy_mean, policy.occupancy_std)
        x, allowed = augment_and_guard(x, count)
        eligible = np.repeat((obs[:8640, policy.comfort_now_idx] > .5) & (count > 1e-8)
                             & (np.arange(8640) >= 36), len(policy.zones))
        records.append({'pair': [meta['building'], meta['weather']],
                        'x': x.reshape(-1, x.shape[-1])[eligible],
                        'allowed': np.repeat(allowed, len(policy.zones))[eligible],
                        'y': (truth.reshape(-1)[eligible] <= 1e-8).astype(float),
                        'days': np.repeat(np.arange(8640)//288, len(policy.zones))[eligible],
                        'reference_trajectory_sha256': ref_summary['trajectory_sha256'],
                        'audit_diagnostics_sha256': summary['diagnostics_sha256']})
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    protocol = read(directory/'protocol.json')
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    assert not (directory/'report.json').exists(), 'Preserve terminal outcomes; do not overwrite/retry.'
    records = load_records(protocol)
    fit_x = np.concatenate([r['x'][r['days'] < 14] for r in records])
    fit_y = np.concatenate([r['y'][r['days'] < 14] for r in records])
    model, optimization = fit(fit_x, fit_y, protocol['model'])
    print(json.dumps({'optimization': optimization}), flush=True)
    reports = {}
    for guarded in (False, True):
        cal_y, cal_p = [], []
        for r in records:
            mask = (r['days'] >= 15) & (r['days'] < 20)
            p = predict(model, r['x'][mask])
            if guarded: p = np.where(r['allowed'][mask], p, -1.)
            cal_y.append(r['y'][mask]); cal_p.append(p)
        cal_y, cal_p = np.concatenate(cal_y), np.concatenate(cal_p)
        threshold = calibrated_threshold(cal_y, cal_p)
        # No calibrated threshold may ever re-enable protected arrival windows.
        if threshold < 0.: threshold = 1.+1e-9
        rows = []
        for r in records:
            mask = r['days'] >= 21
            p = predict(model, r['x'][mask])
            if guarded: p = np.where(r['allowed'][mask], p, -1.)
            rows.append({'pair': r['pair'], **metrics(r['y'][mask], p, threshold, r['days'][mask]),
                         'arrival_blocked_rows': int(np.sum(~r['allowed'][mask])) if guarded else 0})
        gate = protocol['test_gate']
        passed = optimization['converged'] and all(
            r['precision_empty'] >= gate['minimum_precision']
            and r['recall_empty'] >= gate['minimum_recall']
            and r['classified_empty'] >= gate['minimum_classifications']
            and len(r['days']) >= gate['minimum_days']
            and r['worst_day_precision'] >= gate['minimum_day_precision'] for r in rows)
        name = 'arrival_guarded' if guarded else 'unguarded_diagnostic_only'
        reports[name] = {'threshold': threshold, 'calibration': metrics(
            cal_y, cal_p, threshold, np.zeros(len(cal_y))), 'test_rows': rows,
            'passes_predictability_gate': bool(passed)}
        print(json.dumps({name: reports[name]}), flush=True)
    # Research checkpoint only. No controller import, action or exported notebook.
    np.savez_compressed(directory/'research_checkpoint.npz', **{k: np.asarray(v) for k, v in model.items()})
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    write(directory/'report.json', {'scope': __doc__, 'optimization': optimization, 'models': reports,
          'train_records': len(fit_y), 'calibration_records': len(cal_y),
          'inputs': [{k: r[k] for k in ('pair', 'reference_trajectory_sha256', 'audit_diagnostics_sha256')} for r in records],
          'research_checkpoint_sha256': sha(directory/'research_checkpoint.npz'),
          'passes_predictability_gate': reports['arrival_guarded']['passes_predictability_gate'],
          'previously_examined_validation': True, 'known_geometry_only': True,
          'actual_reward_improvement_proven': False, 'submission_exported': False,
          'public_target_verified': False})


if __name__ == '__main__':
    main()
