#!/usr/bin/env python3
"""Verify a standalone core on saved actions; not a submission export.

The same frozen core supports both pressure flag values. This checks NumPy/
Python action parity and reset reproducibility, not simulator/RPC/container
parity or score qualification. No failed research gate is overridden.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import ast
import hashlib
import inspect
from pathlib import Path
import sys
import types
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from assess_predictive_trials import read, write, sha, episode
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy


def standalone_core():
    paths = []
    for cls in reversed(JointEnergyPolicy.__mro__):
        if cls is object: continue
        path = Path(inspect.getsourcefile(cls)).resolve()
        if path not in paths: paths.append(path)
    chunks = ['"""Unqualified standalone controller core, not a submission artifact."""\nfrom __future__ import annotations\n']
    for path in paths:
        lines = [line for line in path.read_text().splitlines()
                 if not line.startswith(('from __future__ import ', 'from smart_buildings.learning.'))]
        chunks.append('\n# Source: '+str(path.relative_to(ROOT))+'\n'+'\n'.join(lines)+'\n')
    source = '\n'.join(chunks)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split('.')[0] in ('numpy', 'json', 're') for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module in ('__future__', 'collections', 'dataclasses', 'pathlib', 'typing')
    return source, {str(p.relative_to(ROOT)): sha(p) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, source_hashes = standalone_core()
    source_path = args.output.with_suffix('.core.py')
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source)
    module = types.ModuleType('standalone_joint_core')
    module.__file__ = str(source_path)
    sys.modules[module.__name__] = module
    exec(compile(source, str(source_path), 'exec'), module.__dict__)
    rows = []
    for folder in args.profiles:
        original_summary = read(folder/'summary.json')
        s, m, obs, _ = episode(folder, original_summary['options'], original_summary['steps'])
        for path, digest in source_hashes.items(): assert m['sources'][path] == digest
        with np.load(folder/'trajectory.npz', allow_pickle=False) as z:
            actions, discrete = z['actions'], z['discrete']
        policy = module.JointEnergyPolicy(m['meta'], None, m['config'], **m['options'])
        for i, observation in enumerate(obs[:-1]):
            command = policy.get_action(observation)
            np.testing.assert_array_equal(command['continuous_action'], actions[i], err_msg=f'action{i}')
            np.testing.assert_array_equal(command['discrete_action'], discrete[i], err_msg=f'discrete{i}')
        policy.reset()
        for i in range(min(288, len(actions))):
            command = policy.get_action(obs[i])
            np.testing.assert_array_equal(command['continuous_action'], actions[i])
            np.testing.assert_array_equal(command['discrete_action'], discrete[i])
        rows.append({'profile': str(folder), 'steps': len(actions), 'all_actions_exact': True,
                     'reset_first288_exact': True, 'options': m['options'],
                     'reference_python': m['python'], 'reference_packages': m['packages'],
                     'reference_trajectory_sha256': s['trajectory_sha256']})
        print({'profile': str(folder), 'all_actions_exact': True}, flush=True)
    assert all(sha(ROOT/p) == digest for p, digest in source_hashes.items())
    write(args.output, {'scope': __doc__, 'python': sys.version, 'numpy': np.__version__,
          'core_source_sha256': sha(source_path), 'controller_sources': source_hashes, 'rows': rows,
          'submission_exported': False, 'simulator_or_RPC_container_parity_claimed': False,
          'public_target_verified': False})


if __name__ == '__main__':
    main()
