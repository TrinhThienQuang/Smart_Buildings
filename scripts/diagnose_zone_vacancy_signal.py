#!/usr/bin/env python3
"""Test whether causal thermal residuals identify empty individual rooms.

Actual per-zone people are privileged OFFLINE labels only. Features have no
zone ID, scenario ID, future weather, future command, or true current internal
state. Prediction errors become available two calls after they were issued.
No control actions, simulator rollouts, notebook or deployed weights are made.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from assess_predictive_trials import read, write, sha, episode
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


def feature_history(obs, old_predictions, old_b, temperature_indices, count_index,
                    hour_indices, temperature_mean, temperature_std, count_mean, count_std):
    """All row-t features use observations<=t and predictions/parameters<=t-2."""
    steps, zones = old_predictions.shape
    temperatures = obs[:steps, temperature_indices]*temperature_std+temperature_mean
    count = obs[:steps, count_index]*count_std+count_mean
    history = np.zeros((4, zones))
    power_history = np.zeros(zones)
    features = np.zeros((steps, zones, 15))
    for t in range(2, steps):
        # The room sensor at t reports the end of command t-2.
        error = temperatures[t]-old_predictions[t-2]
        for j, alpha in enumerate((1., 1./3., 1./12., 1./36.)):
            history[j] += alpha*(error-history[j])
        mature_b = np.maximum(old_b[t-2], .03)/1000.
        power_history += (error/mature_b-power_history)/12.
        common = [float(obs[t, hour_indices[0]]), float(obs[t, hour_indices[1]]),
                  float(count[t]/zones), float((count[t]/zones)**2),
                  float((count[t]-count[t-1])/zones)]
        features[t, :, :5] = common
        features[t, :, 5:9] = history.T
        features[t, :, 9] = power_history/1000.
        features[t, :, 10] = temperatures[t]-np.median(temperatures[t])
        features[t, :, 11] = temperatures[t]-temperatures[t-1]
        features[t, :, 12] = temperatures[t]-295.
        features[t, :, 13] = old_b[t-2]
        features[t, :, 14] = (temperatures[t]-temperatures[max(0, t-12)])/12.
    return features, count


def fit_logistic(x, y):
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
    x = np.column_stack((np.ones(len(x)), np.clip((x-mean)/std, -8., 8.)))
    def loss(w):
        logits = x@w
        return (float(np.mean(np.logaddexp(0., logits)-y*logits)+.001*np.dot(w[1:], w[1:])),
                x.T@(expit(logits)-y)/len(y)+np.r_[0., .002*w[1:]])
    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 300, 'ftol': 1e-10})
    if not result.success:
        raise ValueError(result.message)
    return mean, std, result.x


def predict(model, x):
    mean, std, w = model
    return expit(np.column_stack((np.ones(len(x)), np.clip((x-mean)/std, -8., 8.)))@w)


def metrics(y, probabilities, threshold, days):
    chosen = probabilities >= threshold
    true = int(np.sum(chosen & (y == 1)))
    false = int(np.sum(chosen & (y == 0)))
    precision = true/max(true+false, 1)
    daily = []
    for day in np.unique(days):
        selection = chosen & (days == day)
        if selection.any():
            daily.append({'day': int(day), 'classified_empty': int(selection.sum()),
                          'precision': float(y[selection].mean())})
    return {'precision_empty': precision, 'recall_empty': true/max(int(y.sum()), 1),
            'false_empty_rate_among_occupied': false/max(int(np.sum(y == 0)), 1),
            'classified_empty': true+false, 'true_empty': true, 'occupied_misclassified': false,
            'eligible_empty': int(y.sum()), 'eligible_occupied': int(np.sum(y == 0)),
            'days': daily, 'worst_day_precision': min((d['precision'] for d in daily), default=0.)}


def calibrated_threshold(y, probabilities):
    order = np.argsort(-probabilities, kind='stable')
    yp, pp = y[order], probabilities[order]
    tp = np.cumsum(yp)
    count = np.arange(1, len(y)+1)
    # Equal-probability records are selected together, including ties.
    endpoints = np.r_[pp[:-1] != pp[1:], True]
    eligible = (endpoints & (count >= 100) & (tp/count >= .995)
                & ((count-tp)/max(int(np.sum(y == 0)), 1) <= .001))
    ids = np.flatnonzero(eligible)
    return float(pp[ids[-1]]) if len(ids) else 1.+1e-9


def main():
    directory = ROOT/'experiments/evidence/v30-zone-vacancy-signal-20261210'
    protocol = read(directory/'protocol.json')
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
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
        with np.load(folder/'diagnostics.npz', allow_pickle=False) as z:
            prediction, b, truth = z['physical_prediction'], z['controller_theta'][:, :, 1], z['zone_occupancy']
        x, count = feature_history(obs, prediction, b, policy.t_indices, policy.occupancy_index,
                                  (policy.hod_sin_idx, policy.hod_cos_idx),
                                  policy._zone_mean, policy._zone_std, policy.occupancy_mean, policy.occupancy_std)
        t = np.repeat(np.arange(8640), len(policy.zones))
        eligible = np.repeat((obs[:8640, policy.comfort_now_idx] > .5) & (count > 1e-8)
                             & (np.arange(8640) >= 36), len(policy.zones))
        records.append({'pair': [meta['building'], meta['weather']], 'x': x.reshape(-1, x.shape[-1])[eligible],
                        'y': (truth.reshape(-1)[eligible] <= 1e-8).astype(float),
                        'days': (t[eligible]//288),
                        'reference_trajectory_sha256': ref_summary['trajectory_sha256'],
                        'audit_diagnostics_sha256': summary['diagnostics_sha256']})
    reports = {}
    for name, nfeatures in [('clock_global_only', 5), ('causal_thermal_residuals', 15)]:
        fit_x = np.concatenate([r['x'][r['days'] < 14, :nfeatures] for r in records])
        fit_y = np.concatenate([r['y'][r['days'] < 14] for r in records])
        model = fit_logistic(fit_x, fit_y)
        # Entire days14 and20 are purge gaps between fit/calibration/test.
        cal_x = np.concatenate([r['x'][(r['days'] >= 15) & (r['days'] < 20), :nfeatures] for r in records])
        cal_y = np.concatenate([r['y'][(r['days'] >= 15) & (r['days'] < 20)] for r in records])
        cal_prob = predict(model, cal_x)
        threshold = calibrated_threshold(cal_y, cal_prob)
        rows = []
        for r in records:
            selected = r['days'] >= 21
            rows.append({'pair': r['pair'], **metrics(r['y'][selected], predict(model, r['x'][selected, :nfeatures]),
                                                     threshold, r['days'][selected])})
        gate = protocol['test_gate']
        passed = all(r['precision_empty'] >= gate['minimum_precision']
                     and r['recall_empty'] >= gate['minimum_recall']
                     and r['classified_empty'] >= gate['minimum_classifications']
                     and len(r['days']) >= gate['minimum_days']
                     and r['worst_day_precision'] >= gate['minimum_day_precision'] for r in rows)
        reports[name] = {'calibrated_empty_probability_threshold': threshold,
                         'test_rows': rows, 'passes_predictability_gate': passed,
                         'train_records': len(fit_y), 'calibration_records': len(cal_y)}
        print(json.dumps({name: reports[name]}), flush=True)
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    write(directory/'report.json', {'scope': __doc__, 'models': reports,
          'inputs': [{k: r[k] for k in ('pair', 'reference_trajectory_sha256', 'audit_diagnostics_sha256')} for r in records],
          'passes_predictability_gate': reports['causal_thermal_residuals']['passes_predictability_gate'],
          'known_geometry_only': True, 'actual_reward_improvement_proven': False,
          'submission_exported': False, 'public_target_verified': False})


if __name__ == '__main__':
    main()
