#!/usr/bin/env python3
"""Adjudicate the predeclared combined controller by official total reward.

This protocol does not reclassify any standalone gate. It reports comfort
changes explicitly and requires the joint hypothesis's stronger total-score
gain plus prospective robustness qualification before any export.
"""
import argparse
from pathlib import Path
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha, episode, compare_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.directory/'protocol.json')
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    workers = read(args.directory/'workers.json')
    pending = [w['label'] for w in workers if not (ROOT/w['output']/'summary.json').exists()]
    write(args.directory/'assessment_status.json', {'pending': pending})
    if pending:
        print({'pending': pending})
        return
    assert len(workers) == len(protocol['pairs'])
    rows = []
    for pair, worker in zip(protocol['pairs'], workers):
        s, m, obs, reward = episode(ROOT/worker['output'], protocol['options'], protocol['steps'])
        assert [s['building'], s['weather']] == pair
        scores, comfort_deltas = {}, {}
        for name, ref_root in protocol['reference_roots'].items():
            reference = ROOT/ref_root/f'full-{pair[0]}-{pair[1]}'
            ref_summary = read(reference/'summary.json')
            episode(reference, ref_summary['options'], 8640)
            score, comfort = compare_inputs(m, obs, reference)
            scores[name] = score
            comfort_deltas[name] = s['comfort_loss']-comfort
        rows.append({'pair': pair, 'candidate_score': s['score'], 'baseline_scores': scores,
                     'relative_reductions': {name: 1.-s['score']/score for name, score in scores.items()},
                     'comfort_loss': s['comfort_loss'], 'comfort_deltas': comfort_deltas,
                     'energy_loss': s['energy_loss'], 'carbon_loss': s['carbon_loss'],
                     'diagnostics': s['policy_diagnostics'], 'trajectory_sha256': s['trajectory_sha256']})
    primary = protocol['primary_reference']
    baseline = np.array([r['baseline_scores'][primary] for r in rows])
    candidate = np.array([r['candidate_score'] for r in rows])
    gain = 1.-candidate.mean()/baseline.mean()
    worst_loo_delta = max(float(np.delete(candidate-baseline, i).mean()) for i in range(len(rows)))
    gate = protocol['gate']
    passed = (gain >= gate['minimum_mean_score_reduction']
              and sum(candidate < baseline) >= gate['minimum_pair_wins']
              and max(candidate/baseline-1.) <= gate['maximum_pair_relative_regression']
              and worst_loo_delta <= 0.
              and all(r['relative_reductions']['aligned'] >= -gate['maximum_pair_relative_regression_vs_aligned'] for r in rows))
    write(args.directory/'assessment.json', {'rows': rows, 'primary_reference': primary,
          'mean_score_reduction': gain, 'wins': int(np.sum(candidate < baseline)),
          'worst_leave_one_out_mean_delta': worst_loo_delta, 'passes_joint_total_reward_gate': bool(passed),
          'standalone_component_gates_unchanged': True,
          'comfort_is_in_official_reward_and_reported_separately': True,
          'requires_full_train_stress_development_runtime': True,
          'submission_exported': False, 'public_target_verified': False})
    print({'mean_score_reduction': gain, 'passes_joint_total_reward_gate': bool(passed)})


if __name__ == '__main__':
    main()
