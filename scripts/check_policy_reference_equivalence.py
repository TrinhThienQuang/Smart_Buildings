#!/usr/bin/env python3
"""Check every action on a verified deterministic reference trajectory.

An exact result certifies reference reuse by induction, not a fresh rollout:
same initial seed + unchanged simulator + identical actions => same next state.
A first mismatch requires a new closed-loop simulation; no reference score is
assigned to a changed policy on that pair.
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import numpy as np
    from smart_buildings.learning.deep_heating_recovery_policy import DeepHeatingRecoveryPolicy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', type=Path, required=True)
    parser.add_argument('--options', type=Path, required=True, help='Protocol JSON containing options')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    options = json.loads(args.options.read_text())['options']
    rows = []
    used_sources = {str(Path(__file__).resolve().relative_to(ROOT)): sha(__file__)}
    for folder in args.profiles:
        meta = json.loads((folder / 'metadata.json').read_text())
        summary = json.loads((folder / 'summary.json').read_text())
        for name, suffix in [('metadata', '.json'), ('trajectory', '.npz')]:
            if sha(folder / (name + suffix)) != summary[name + '_sha256']:
                raise ValueError('Reference artifact changed')
        for path, digest in meta['sources'].items():
            if sha(ROOT / path) != digest:
                raise ValueError('Reference source changed: ' + path)
        if summary['steps'] != 8640:
            raise ValueError('Reference is not a full month')
        policy = DeepHeatingRecoveryPolicy(meta['meta'], None, meta['config'], **options)
        for cls in type(policy).__mro__:
            if cls is not object:
                path = Path(inspect.getsourcefile(cls)).resolve()
                used_sources[str(path.relative_to(ROOT))] = sha(path)
        mismatch = None
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as z:
            observations, actions, discrete = z['observations'], z['actions'], z['discrete']
        if len(actions) != 8640 or len(observations) != 8641 or len(discrete) != 8640:
            raise ValueError('Unexpected reference trajectory shapes')
        for step, obs in enumerate(observations[:-1]):
            action = policy.get_action(obs)
            if not (np.array_equal(action['continuous_action'], actions[step])
                    and np.array_equal(action['discrete_action'], discrete[step])):
                mismatch = step
                break
        row = {'profile': str(folder), 'pair': [meta['building'], meta['weather']],
               'exact_all_8640_actions': mismatch is None,
               'first_mismatch_step': mismatch,
               'reference_trajectory_sha256': summary['trajectory_sha256'],
               'reused_score': summary['score'] if mismatch is None else None,
               'evidence_type': 'Verified reference reuse' if mismatch is None else 'Requires new closed-loop simulation'}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if any(sha(ROOT / path) != digest for path, digest in used_sources.items()):
        raise ValueError('Used source changed during equivalence checking')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'controller': 'DeepHeatingRecoveryPolicy', 'options': options,
                                     'sources': used_sources, 'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()
