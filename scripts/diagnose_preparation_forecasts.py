#!/usr/bin/env python3
"""Validate forecast qualification using only matured, actually executed history.

Old parameters and exogenous forecasts are frozen at issue time. The replay
does not occur until the executed commands and delayed room target exist.
No future command, room sensor or simulator state is supplied to the guard.
This is conditional model qualification, not reward improvement.
"""
import argparse
import json
import inspect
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
    for cls in (FastThermalLoadPolicy, FilteredMassObserver, HistoricalForcingForecast,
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
        slow = FilteredMassObserver(meta['meta'], None, meta['config'])
        forcing = HistoricalForcingForecast(meta['meta'], [c['oat_idx'] for c in fast.ahu_controllers], fast.tw_idx)
        validator = OnlineThermalValidation(fast, slow, forcing,
                        calibration_start=protocol['calibration_start'], stride=protocol['stride'])
        origins, matured = {}, []
        for step, original in enumerate(observations):
            obs = original.astype(float)
            forcing.update(obs)
            measured = obs[fast.t_indices]*fast._zone_std+fast._zone_mean
            now, _ = fast._update(measured)
            slow.current_observation = obs
            slow._update(measured)
            snapshot, finished = validator.update(step, obs, now,
                                issue=step+37 <= len(actions))
            if snapshot is not None and step >= protocol['scoring_start']:
                origins[step] = {'phase': snapshot.decision['phase'],
                                 'eligible': snapshot.decision['eligible'],
                                 'counts': snapshot.decision['counts'],
                                 'maximum_radius_k': {str(h): float(r.max()) for h,r in snapshot.decision['radii'].items()}}
            matured.extend(r for r in finished if r['origin'] in origins)
            if step < len(actions):
                command = {'continuous_action': actions[step].copy(),
                           'discrete_action': discrete[step].copy()}
                validator.record_command(step, command)
                for model in (fast, slow):
                    model.history.append((command, obs.copy()))
        preparation = {s: r for s, r in origins.items() if r['phase'] == 'preparation'}
        eligible = {s: r for s, r in preparation.items() if r['eligible']}
        fraction = len(eligible)/len(preparation) if preparation else 0.
        days = len({s//288 for s in eligible})
        stats = {}
        for h in (12, 36):
            records = [r for r in matured if r['horizon'] == h and r['origin'] in eligible]
            if records:
                error = np.asarray([r['error'] for r in records])
                legacy = np.asarray([r['legacy_error'] for r in records])
                radius = np.asarray([r['radius'] for r in records])
                stats[str(h)] = {'rmse_k': float(np.sqrt(np.mean(error**2))),
                                 'legacy_rmse_k': float(np.sqrt(np.mean(legacy**2))),
                                 'absolute_error_p95_k': float(np.quantile(abs(error), .95)),
                                 'interval_coverage': float(np.mean(abs(error) <= radius)),
                                 'maximum_empirical_radius_k': float(radius.max()),
                                 'origins': len(records)}
            else:
                stats[str(h)] = None
        diagnostics = {}
        reference_metrics = read(ROOT/protocol['reference_report'])
        reference_row = next(r for r in reference_metrics['rows'] if r['pair'] == [meta['building'], meta['weather']])
        equivalent = {}
        for h in (12,36):
            records = [r for r in matured if r['horizon']==h and r['phase']=='preparation']
            values = np.asarray([r['error'] for r in records])
            zone_p95 = np.quantile(abs(values),.95,axis=0)
            worst = np.argsort(zone_p95)[-5:][::-1]
            diagnostics[str(h)] = {'all_preparation_p95_k':float(np.quantile(abs(values),.95)),
                                  'top_zone_p95_k':[{'zone':fast.zones[i]['vav_id'],'p95_k':float(zone_p95[i])} for i in worst]}
            records = [r for r in matured if r['horizon']==h and r['origin']%24==0]
            values = np.asarray([r['error'] for r in records])
            actual = {'rmse_k':float(np.sqrt(np.mean(values**2))),
                      'absolute_error_p95_k':float(np.quantile(abs(values),.95)), 'samples':len(records)}
            expected = reference_row['metrics']['hybrid_filtered'][str(h)]['all']
            assert actual['samples']==expected['samples']
            np.testing.assert_allclose([actual['rmse_k'],actual['absolute_error_p95_k']],
                                       [expected['rmse_k'],expected['absolute_error_p95_k']],rtol=1e-12,atol=1e-12)
            equivalent[str(h)] = actual
        gate = protocol['gate']
        passed = (fraction >= gate['minimum_preparation_eligibility_fraction']
                  and days >= gate['minimum_eligible_preparation_days']
                  and len(eligible) >= gate['minimum_eligible_preparation_origins'])
        for h, limit in gate['maximum_p95_k'].items():
            st = stats[h]
            passed &= bool(st and st['absolute_error_p95_k'] <= limit
                           and st['interval_coverage'] >= gate['minimum_interval_coverage']
                           and st['rmse_k'] <= (1.+gate['maximum_relative_rmse_regression'])*st['legacy_rmse_k'])
        row = {'pair': [meta['building'], meta['weather']],
               'preparation_origins': len(preparation), 'eligible_preparation_origins': len(eligible),
               'eligible_preparation_days': days, 'eligibility_fraction': fraction,
               'metrics': stats, 'passes_guard_gate': bool(passed),
               'preparation_phase_diagnostics':diagnostics, 'retrospective_matches_original_causal_audit':equivalent,
               'preparation_decision_trace':[{'origin':step,**r} for step,r in preparation.items()],
               'reference_trajectory_sha256': reference['trajectory_sha256']}
        rows.append(row)
        print(json.dumps(row), flush=True)
    assert all(sha(ROOT/p) == digest for p, digest in sources.items())
    write(args.output, {'scope': __doc__, 'sources': sources, 'rows': rows,
                        'diagnostic_pair_gate_pass': all(r['passes_guard_gate'] for r in rows),
                        'old_unconditional_model_gate_still_failed': True,
                        'reward_improvement_proven': False, 'public_target_verified': False})


if __name__ == '__main__':
    main()
