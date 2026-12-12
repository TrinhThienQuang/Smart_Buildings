#!/usr/bin/env python3
"""Verify deterministic reference reuse; never call it a fresh rollout."""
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
from assess_predictive_trials import read, write, sha, episode


def main():
    import numpy as np
    from smart_buildings.learning.triggered_heating_recovery_policy import TriggeredHeatingRecoveryPolicy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--profiles', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.protocol)
    assert all(sha(ROOT/p) == digest for p, digest in protocol['sources'].items())
    used = {Path(__file__).resolve(), ROOT/'scripts/assess_predictive_trials.py', args.protocol.resolve()}
    used.update(Path(inspect.getsourcefile(c)).resolve()
                for c in TriggeredHeatingRecoveryPolicy.__mro__ if c is not object)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in used}
    rows = []
    for folder in args.profiles:
        reference = read(folder/'summary.json')
        summary, meta, observations, _ = episode(folder, reference['options'], 8640)
        with np.load(folder/'trajectory.npz', allow_pickle=False) as z:
            actions, discrete = z['actions'], z['discrete']
        policy = TriggeredHeatingRecoveryPolicy(meta['meta'], None, meta['config'], **protocol['options'])
        mismatch = None
        for step, obs in enumerate(observations[:-1]):
            action = policy.get_action(obs)
            if not (np.array_equal(action['continuous_action'], actions[step])
                    and np.array_equal(action['discrete_action'], discrete[step])):
                mismatch = step
                break
        row = {'pair': [summary['building'], summary['weather']],
               'all8640_actions_exact': mismatch is None, 'first_mismatch_step': mismatch,
               'reused_reference_score': summary['score'] if mismatch is None else None,
               'reference_trajectory_sha256': summary['trajectory_sha256'],
               'heating_trigger_zone_calls': policy.heating_trigger_zone_calls,
               'evidence_type': 'Verified deterministic reference reuse' if mismatch is None else 'New closed-loop simulation required'}
        rows.append(row)
        print(json.dumps(row), flush=True)
    assert all(sha(ROOT/p) == digest for p, digest in sources.items())
    write(args.output, {'scope': __doc__, 'sources': sources, 'options': protocol['options'],
                        'rows': rows, 'is_new_rollout': False, 'public_target_verified': False})


if __name__ == '__main__': main()
