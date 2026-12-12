#!/usr/bin/env python3
"""Adjudicate a fixed paired energy screen only after every episode completes."""
import argparse
from pathlib import Path
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha, episode, compare_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.directory/'screen_protocol.json')
    assert all(sha(ROOT/p) == digest for p, digest in protocol['sources'].items())
    workers = read(args.directory/'workers.json')
    pending = [w['label'] for w in workers if not (ROOT/w['output']/'summary.json').exists()]
    write(args.directory/'assessment_status.json', {'pending': pending})
    if pending:
        print({'pending': pending})
        return
    assert len(workers) == len(protocol['pairs'])
    rows = []
    for (building, weather), worker in zip(protocol['pairs'], workers):
        folder = ROOT/worker['output']
        s, m, obs, _ = episode(folder, protocol['options'], protocol['steps'])
        assert [s['building'], s['weather']] == [building, weather]
        reference = ROOT/protocol['reference_root']/f'full-{building}-{weather}'
        baseline, comfort = compare_inputs(m, obs, reference)
        with np.load(reference/'trajectory.npz', allow_pickle=False) as z:
            reward = z['reward'][:protocol['steps']]
        weights = np.array([m['weights'][k] for k in
                           ['productivity_weight', 'energy_cost_weight', 'carbon_emission_weight']])
        weights /= weights.sum()
        base_components = reward[:, 1:].mean(0)*weights
        rows.append({'pair': [building, weather], 'baseline_score': baseline,
                     'candidate_score': s['score'], 'relative_reduction': 1-s['score']/baseline,
                     'comfort_delta': s['comfort_loss']-comfort,
                     'energy_carbon_reduction': float(base_components[1:].sum()-s['energy_loss']-s['carbon_loss']),
                     'policy_diagnostics': s['policy_diagnostics'],
                     'trajectory_sha256': s['trajectory_sha256']})
    gate = protocol['gate']
    gain = 1-sum(r['candidate_score'] for r in rows)/sum(r['baseline_score'] for r in rows)
    engagement = {name: sum(r['policy_diagnostics'][name] for r in rows)
                  for name in ('heating_trigger_zone_calls', 'held_cooling_zone_calls')}
    passed = (gain >= gate['minimum_mean_score_reduction']
              and all(r['relative_reduction'] >= -gate['maximum_pair_relative_regression']
                      and r['comfort_delta'] <= gate['maximum_absolute_pair_comfort_increase'] for r in rows))
    for name, value in engagement.items():
        if 'minimum_'+name in gate:
            passed &= value >= gate['minimum_'+name]
    coverage = None
    if 'additional_coverage_gate' in protocol:
        coverage_gate = protocol['additional_coverage_gate']
        row = next(r for r in rows if r['pair'] == coverage_gate['pair'])
        days = row['policy_diagnostics']['recovery_days']
        coverage = {'pair': row['pair'], 'recovery_days': days,
                    'passes_gate': len(days) >= coverage_gate['minimum_distinct_recovery_days']}
        passed &= coverage['passes_gate']
    result = {'rows': rows, 'mean_score_reduction': gain, 'engagement': engagement,
              'mechanism_coverage': coverage,
              'passes_screen': bool(passed), 'not_public_qualification': True,
              'submission_exported': False}
    write(args.directory/'screen_assessment.json', result)
    print(result)


if __name__ == '__main__':
    main()
