#!/usr/bin/env python3
"""Prove local simulator branch parity before a non-deployable headroom study.

The production controller still receives participant observations only.
Deep-copied simulator state is used exclusively by this offline diagnostic;
it is never exported, used for inference or reported as a competition score.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import copy
import hashlib
import inspect
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import pickle
    import importlib.metadata
    from oracle_branch_runtime import clone_environment, capture_rng, restore_rng
    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
    from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
    directory = ROOT/'experiments/evidence/v28-oracle-clone-fixed-20261210'
    directory.mkdir(exist_ok=True)
    scenario = ROOT/'smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin'
    protocol = json.loads((directory/'protocol.json').read_text())
    random.seed(42); np.random.seed(42)
    env = load_hybrid_environment(scenario)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = create_building_meta_data(env, scenario.parent)
    config = json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text())
    policy = AlignedBandPolicy(meta, env.action_spec(), config, **protocol['options'])
    used = {Path(__file__).resolve(), scenario, ROOT/'configs/frozen_adaptive_champion.json', ROOT/'scripts/oracle_branch_runtime.py'}
    used.update(Path(inspect.getsourcefile(c)).resolve() for c in type(policy).__mro__ if c is not object)
    used.update(p for p in (ROOT/'smart_buildings').rglob('*.py') if '/learning/' not in str(p))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = {str(p.relative_to(ROOT)): sha(p) for p in used}
    assert all(sha(ROOT/p)==digest for p,digest in protocol['sources'].items())
    obs, _ = env.reset(seed=42)
    for _ in range(protocol['warmup_steps']):
        action = policy.get_action(obs)
        obs, _, terminated, truncated, _ = env.step(validate_action(action, env.action_spec()))
        assert not terminated and not truncated
    started = time.monotonic()
    before_clone = capture_rng()
    clone_env, clone_policy, clone_obs = clone_environment(env), copy.deepcopy(policy), obs.copy()
    assert pickle.dumps(capture_rng()) == pickle.dumps(before_clone)
    clone_s = time.monotonic()-started
    losses = [0., 0.]
    for step in range(protocol['parity_steps']):
        action, clone_action = policy.get_action(obs), clone_policy.get_action(clone_obs)
        for key in action:
            np.testing.assert_array_equal(action[key], clone_action[key])
        before = capture_rng()
        obs, reward, terminal, truncated, _ = env.step(validate_action(action, env.action_spec()))
        after = capture_rng()
        restore_rng(before)
        clone_obs, clone_reward, clone_terminal, clone_truncated, _ = clone_env.step(
                                    validate_action(clone_action, clone_env.action_spec()))
        assert pickle.dumps(capture_rng()) == pickle.dumps(after), 'Branch consumed a different random stream'
        restore_rng(after)
        np.testing.assert_array_equal(obs, clone_obs)
        assert reward == clone_reward and terminal == clone_terminal and truncated == clone_truncated
        assert not terminal and not truncated
        losses[0] -= reward; losses[1] -= clone_reward
        if (step+1)%96 == 0:
            (directory/'progress.json').write_text(json.dumps({'verified_steps': step+1,
                     'elapsed_s': time.monotonic()-started, 'pid': os.getpid()}))
    assert all(sha(ROOT/p) == digest for p, digest in sources.items())
    receipt = {'scope': __doc__, 'sources': sources, 'warmup_steps': protocol['warmup_steps'],
               'parity_steps': protocol['parity_steps'], 'exact_observation_action_reward_parity': True,
               'clone_seconds': clone_s, 'global_rng_unchanged_by_clone': True,
               'protocol_sha256': sha(directory/'protocol.json'), 'superlu_cache_rebuilt_in_copy_only': True,
               'rng_streams': ['python','numpy','numba_numpy','numba_python'],
               'packages': {p: importlib.metadata.version(p) for p in ['numpy','scipy','numba']}, 'branch_reward_sums_identical': losses[0] == losses[1],
               'production_input_scope': 'Participant observations and metadata only',
               'headroom_or_score_improvement_proven': False, 'public_target_verified': False}
    (directory/'receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({k: v for k, v in receipt.items() if k != 'sources'}), flush=True)


if __name__ == '__main__':
    main()
