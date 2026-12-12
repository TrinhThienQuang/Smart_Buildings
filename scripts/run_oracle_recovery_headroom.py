#!/usr/bin/env python3
"""Offline headroom among fixed recovery profiles, not a deployable controller.

Root states stay on a verified aligned baseline trajectory. At five declared
preparation origins, simulate three independent24h branches. Only afterward
identify the best observed reward. No model planner is enabled; no future or
simulator state enters any policy. These branches are not full-month scores
and their gains cannot be summed into a claimed deployable improvement.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import copy
import inspect
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assess_predictive_trials import read, write, sha, assert_reward_reconstruction
from oracle_branch_runtime import clone_environment, capture_rng, restore_rng


def main():
    import numpy as np
    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
    from smart_buildings.learning.short_horizon_recovery_policy import ShortHorizonRecoveryPolicy
    from smart_buildings.learning.historical_forcing_forecast import HistoricalForcingForecast
    evidence = ROOT/'experiments/evidence/v28-oracle-headroom-20261210'
    protocol = read(evidence/'protocol.json')
    clone_receipt = read(ROOT/protocol['clone_receipt'])
    assert clone_receipt['exact_observation_action_reward_parity']
    assert clone_receipt['global_rng_unchanged_by_clone']
    for sources in (protocol['sources'], clone_receipt['sources']):
        assert all(sha(ROOT/p) == digest for p, digest in sources.items())
    reference = ROOT/protocol['reference_profile']
    ref_meta, ref_summary = read(reference/'metadata.json'), read(reference/'summary.json')
    assert sha(reference/'metadata.json') == ref_summary['metadata_sha256']
    assert sha(reference/'trajectory.npz') == ref_summary['trajectory_sha256']
    assert all(sha(ROOT/p) == digest for p, digest in ref_meta['sources'].items())
    with np.load(reference/'trajectory.npz', allow_pickle=False) as z:
        expected = {k: z[k] for k in ('observations', 'actions', 'discrete', 'reward')}
    random.seed(protocol['seed']); np.random.seed(protocol['seed'])
    scenario = ROOT/'smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin'
    env = load_hybrid_environment(scenario); env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = create_building_meta_data(env, scenario.parent)
    def json_value(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, set): return sorted(value)
        return str(value)
    assert json.loads(json.dumps(meta, default=json_value)) == ref_meta['meta']
    policy = ShortHorizonRecoveryPolicy(meta, env.action_spec(), ref_meta['config'],
                                        planning=False, **protocol['options'])
    forecaster = HistoricalForcingForecast(meta, [c['oat_idx'] for c in policy.ahu_controllers], policy.tw_idx)
    used = {Path(__file__).resolve(), scenario, ROOT/'scripts/oracle_branch_runtime.py',
            ROOT/'scripts/assess_predictive_trials.py', ROOT/'configs/frozen_adaptive_champion.json'}
    used.update(Path(inspect.getsourcefile(c)).resolve() for c in type(policy).__mro__ if c is not object)
    used.add(Path(inspect.getsourcefile(HistoricalForcingForecast)).resolve())
    used.update(p for p in (ROOT/'smart_buildings').rglob('*.py') if '/learning/' not in str(p))
    sources = {str(p.relative_to(ROOT)): sha(p) for p in used}
    weights = np.array([env.reward_function.weights[k] for k in
                       ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
    weights /= weights.sum()
    obs, _ = env.reset(seed=protocol['seed'])
    rows, next_branch = [], protocol['warmup_steps']
    for step in range(protocol['maximum_root_steps']):
        np.testing.assert_array_equal(obs, expected['observations'][step])
        forecaster.update(obs)
        hour = float(np.arctan2(obs[policy.hod_sin_idx], obs[policy.hod_cos_idx])%(2*np.pi))*24/(2*np.pi)
        remaining = None if policy.opening_phase is None else (policy.opening_phase-hour)%24
        trigger = (step >= next_branch and remaining is not None and abs(remaining-2.) < 1e-5
                   and not bool(obs[policy.comfort_now_idx] > .5) and forecaster.ready
                   and bool(forecaster.predict(24)['comfort'][-1]))
        if trigger:
            rng = capture_rng()
            branches = []
            for mode in protocol['profiles']:
                restore_rng(rng)
                branch_env, branch_policy = clone_environment(env), copy.deepcopy(policy)
                branch_obs = obs.copy()
                branch_policy.preparation_profile = mode
                responses, observations, actions, discrete = [], [branch_obs.copy()], [], []
                original_reward = branch_env.reward_function.compute_reward
                def capture(info):
                    r = original_reward(info)
                    responses.append([r.agent_reward_value, -r.normalized_productivity_regret,
                                      r.normalized_energy_cost, r.normalized_carbon_emission])
                    return r
                branch_env.reward_function.compute_reward = capture
                for j in range(protocol['branch_steps']):
                    action = branch_policy.get_action(branch_obs)
                    if mode == 'baseline':
                        np.testing.assert_array_equal(action['continuous_action'], expected['actions'][step+j])
                        np.testing.assert_array_equal(action['discrete_action'], expected['discrete'][step+j])
                    branch_obs, reward, terminal, truncated, _ = branch_env.step(
                                                   validate_action(action, branch_env.action_spec()))
                    assert not terminal and not truncated
                    if mode == 'baseline':
                        np.testing.assert_array_equal(branch_obs, expected['observations'][step+j+1])
                        assert reward == expected['reward'][step+j, 0]
                    observations.append(branch_obs.copy())
                    actions.append(action['continuous_action'].copy()); discrete.append(action['discrete_action'].copy())
                rewards = np.asarray(responses)
                assert_reward_reconstruction(rewards, weights)
                folder = ROOT/protocol['result_root']/f'origin-{step}-{mode}'
                folder.mkdir(parents=True, exist_ok=False)
                np.savez_compressed(folder/'trajectory.npz', observations=observations,
                                    actions=actions, discrete=discrete, reward=rewards)
                result = {'origin': step, 'profile': mode, 'steps': protocol['branch_steps'],
                          'loss_sum': float(-rewards[:, 0].sum()),
                          'component_loss_sums': (rewards[:, 1:].sum(0)*weights).tolist(),
                          'end_fabric_mean_k': float(branch_env.building.simulator._solver._mass_temp.mean()),
                          'end_room_mean_k': float(np.mean(branch_obs[policy.t_indices]*policy._zone_std+policy._zone_mean)),
                          'trajectory_sha256': sha(folder/'trajectory.npz'),
                          'oracle_diagnostic_only': True, 'deployable_score_improvement': False}
                write(folder/'summary.json', result)
                branches.append(result)
                print(json.dumps({'origin': step, 'profile': mode, 'loss_sum': result['loss_sum']}), flush=True)
            restore_rng(rng)
            base = next(b for b in branches if b['profile'] == 'baseline')
            best = min(branches, key=lambda b: b['loss_sum'])
            rows.append({'origin': step, 'branches': branches, 'best_oracle_profile': best['profile'],
                         'best_relative_reduction': 1-best['loss_sum']/base['loss_sum']})
            next_branch = step+protocol['branch_steps']
            write(evidence/'progress.json', {'root_step': step, 'completed_origins': len(rows), 'pid': os.getpid()})
            if len(rows) == protocol['origins']:
                break
        action = policy.get_action(obs)
        np.testing.assert_array_equal(action['continuous_action'], expected['actions'][step])
        np.testing.assert_array_equal(action['discrete_action'], expected['discrete'][step])
        obs, reward, terminal, truncated, _ = env.step(validate_action(action, env.action_spec()))
        assert reward == expected['reward'][step, 0] and not terminal and not truncated
    assert len(rows) == protocol['origins']
    assert all(sha(ROOT/p) == digest for p, digest in sources.items())
    write(evidence/'report.json', {'scope': __doc__, 'sources': sources, 'rows': rows,
          'reference_trajectory_sha256': ref_summary['trajectory_sha256'],
          'all_baseline_branches_action_observation_reward_exact': True,
          'terminal_storage_cost_not_proven_equal': True,
          'full_month_or_deployable_improvement_proven': False, 'public_target_verified': False})


if __name__ == '__main__':
    main()
