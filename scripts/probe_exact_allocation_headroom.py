#!/usr/bin/env python3
"""Privileged one-step allocation diagnosis on exactly cloned baseline states.

Use true current room temperatures and a no-HVAC counterfactual to estimate
local response, then test inverse allocations in independent simulator copies.
This is NOT an implementable policy, reward rollout, global physical bound or
full-month score. Alternatives never enter the baseline controller history.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import random
import numpy as np
from assess_predictive_trials import read, write, sha, assert_reward_reconstruction
from oracle_branch_runtime import clone_environment, capture_rng, restore_rng
from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


def room_temperatures(env, policy):
    temperatures = env.building.simulator.building.get_zone_average_temps()
    return np.array([temperatures[z['vav_id'].replace('VAV_', 'room_')] for z in policy.zones])


def branch(env, obs, command, policy, rng, exogenous):
    restore_rng(rng)
    clone = clone_environment(env)
    rewards = []
    original = clone.reward_function.compute_reward
    def capture(info):
        r = original(info)
        rewards.append([r.agent_reward_value, -r.normalized_productivity_regret,
                        r.normalized_energy_cost, r.normalized_carbon_emission])
        return r
    clone.reward_function.compute_reward = capture
    out, reward, terminal, truncated, _ = clone.step(validate_action(command, clone.action_spec()))
    assert not terminal and not truncated and len(rewards) == 1
    clone.reward_function.compute_reward = original
    after_rng = capture_rng()
    return clone, out, np.asarray(rewards), room_temperatures(clone, policy), after_rng


def oracle_command(policy, original_action, allocations, now, free, b):
    a = np.full(policy.n_continuous, -1., np.float32)
    d = np.zeros(policy.n_discrete, np.int32)
    for j in policy.recirculation_indices: a[j] = 1.
    need_water = False
    theta = policy.theta.copy()
    try:
        policy.theta[:, 1] = np.clip(b*1000., .03, 3.)
        for ctrl, inds, lower, upper, tw, oat in allocations:
            result = policy._allocate(ctrl, inds, now[inds], free[inds], lower, upper, tw, oat)
            if result is None: continue
            setpoint, pressure, recirc, damper, valve, _ = result
            d[ctrl['run_discrete_idx']] = 1
            a[ctrl['temp_idx']] = (setpoint-295.)/10.
            a[ctrl['pressure_idx']] = pressure/1000.-1.
            a[ctrl['recirc_idx']] = 2.*recirc-1.
            a[[z['damper_idx'] for z in ctrl['zones']]] = 2.*damper-1.
            a[[z['reheat_idx'] for z in ctrl['zones']]] = 2.*valve-1.
            need_water |= bool(np.max(valve, initial=0.) > 1e-6)
    finally:
        policy.theta[:] = theta
    a[policy.water_temp_idx] = original_action['continuous_action'][policy.water_temp_idx]
    a[policy.water_pressure_idx] = 1. if need_water else -1.
    d[policy.water_discrete_idx] = int(need_water)
    if need_water and policy.pump_reset:
        valve = np.clip((a[policy.valve_indices].astype(float)+1.)/2., 0., 1.)
        peak = float(valve.max(initial=0.))
        if peak > 1e-6:
            pressure = max(.001, 20.*peak**2)
            a[policy.valve_indices] = 2.*valve/np.sqrt(pressure/20.)-1.
            a[policy.water_pressure_idx] = pressure/10.-1.
    return {'continuous_action': np.clip(a, -1., 1.), 'discrete_action': d}


def main():
    directory = ROOT/'experiments/evidence/v30-exact-allocation-headroom-20261210'
    protocol = read(directory/'protocol.json')
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    receipt = read(ROOT/protocol['clone_receipt'])
    assert receipt['exact_observation_action_reward_parity'] and receipt['global_rng_unchanged_by_clone']
    assert all(sha(ROOT/p) == h for p, h in receipt['sources'].items())
    reference = ROOT/protocol['reference_profile']
    meta, summary = read(reference/'metadata.json'), read(reference/'summary.json')
    assert sha(reference/'metadata.json') == summary['metadata_sha256']
    assert sha(reference/'trajectory.npz') == summary['trajectory_sha256']
    assert all(sha(ROOT/p) == h for p, h in meta['sources'].items())
    with np.load(reference/'trajectory.npz', allow_pickle=False) as z:
        expected = {k: z[k] for k in ('observations', 'actions', 'discrete', 'reward')}
    random.seed(protocol['seed']); np.random.seed(protocol['seed'])
    scenario = ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env = load_hybrid_environment(scenario); env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    metadata = create_building_meta_data(env, scenario.parent)
    def default(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, set): return sorted(v)
        return str(v)
    assert json.loads(json.dumps(metadata, default=default)) == meta['meta']
    policy = AlignedBandPolicy(metadata, env.action_spec(), meta['config'], **protocol['options'])
    weights = np.array([meta['weights'][k] for k in
                       ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
    weights /= weights.sum()
    exogenous = [policy.comfort_now_idx, policy.comfort_soon_idx, policy.occupancy_index,
                  policy.hod_sin_idx, policy.hod_cos_idx, policy.dow_sin_idx, policy.dow_cos_idx]
    exogenous += [c['oat_idx'] for c in policy.ahu_controllers]
    exogenous += [z[k] for z in policy.zones for k in ('lo_idx', 'hi_idx') if z[k] is not None]
    allocations = []
    allocator = policy._allocate
    def capture_allocation(ctrl, inds, now, free, lower, upper, tw, oat):
        allocations.append((ctrl, inds, lower.copy(), upper.copy(), tw, oat))
        return allocator(ctrl, inds, now, free, lower, upper, tw, oat)
    policy._allocate = capture_allocation
    obs, _ = env.reset(seed=protocol['seed'])
    rows = []
    for step in range(max(protocol['sample_steps'])+1):
        np.testing.assert_array_equal(obs, expected['observations'][step])
        allocations.clear()
        command = policy.get_action(obs)
        np.testing.assert_array_equal(command['continuous_action'], expected['actions'][step])
        np.testing.assert_array_equal(command['discrete_action'], expected['discrete'][step])
        if step not in protocol['sample_steps']:
            obs, reward, terminal, truncated, _ = env.step(validate_action(command, env.action_spec()))
            assert reward == expected['reward'][step, 0] and not terminal and not truncated
        else:
            original_allocations = list(allocations)
            rng = capture_rng()
            now = room_temperatures(env, policy)
            base_env, base_obs, base_reward, base_end, base_rng = branch(env, obs, command, policy, rng, exogenous)
            np.testing.assert_array_equal(base_obs, expected['observations'][step+1])
            np.testing.assert_array_equal(base_reward[0], expected['reward'][step])
            off = {k: v.copy() for k, v in command.items()}
            off['discrete_action'][:] = 0
            _, _, _, free, _ = branch(env, obs, off, policy, rng, exogenous)
            g, supply, coil = policy._physical(command, obs, now)
            q = coil+g*(supply-base_end)
            original_b = policy.theta[:, 1]/1000.
            effective_b = np.divide(base_end-free, q, out=original_b.copy(), where=np.abs(q)>50.)
            valid = np.isfinite(effective_b) & (effective_b > 0.)
            effective_b = np.clip(np.where(valid, effective_b, original_b), .00003, .003)
            branches = []
            for gain_scale in protocol['gain_scales']:
                allocations.clear()
                candidate = oracle_command(policy, command, original_allocations, now, free, effective_b*gain_scale)
                candidate_env, candidate_obs, reward, end, _ = branch(env, obs, candidate, policy, rng, exogenous)
                np.testing.assert_array_equal(candidate_obs[exogenous], base_obs[exogenous])
                assert_reward_reconstruction(reward, weights)
                folder = ROOT/protocol['result_root']/f'step-{step}-gain-{gain_scale:g}'
                folder.mkdir(parents=True, exist_ok=False)
                np.savez_compressed(folder/'trajectory.npz', observations=np.stack([obs, candidate_obs]),
                                    actions=candidate['continuous_action'][None, :], discrete=candidate['discrete_action'][None, :],
                                    reward=reward, true_start_k=now, true_end_k=end,
                                    no_hvac_end_k=free, baseline_end_k=base_end, effective_b_k_per_w=effective_b)
                components = reward[0, 1:]*weights
                result = {'step': step, 'gain_scale': gain_scale, 'loss': float(-reward[0, 0]),
                          'component_losses': components.tolist(),
                          'end_mass_mean_k_delta': float(candidate_env.building.simulator._solver._mass_temp.mean()
                                                        -base_env.building.simulator._solver._mass_temp.mean()),
                          'trajectory_sha256': sha(folder/'trajectory.npz')}
                write(folder/'summary.json', result)
                branches.append(result)
            base_components = base_reward[0, 1:]*weights
            eligible = [b for b in branches if b['component_losses'][0] <= base_components[0]+1e-12]
            best = min(eligible, key=lambda b: b['loss'], default=None)
            best_loss = min(-float(base_reward[0, 0]), best['loss'] if best is not None else float('inf'))
            rows.append({'step': step, 'baseline_loss': -float(base_reward[0, 0]),
                         'baseline_component_losses': base_components.tolist(), 'branches': branches,
                         'best_comfort_nonregressing_oracle_loss': best_loss,
                         'oracle_relative_reduction': 1.-best_loss/max(-float(base_reward[0, 0]), 1e-12),
                         'valid_effective_gain_zones': int(valid.sum()),
                         'all_baseline_observation_action_reward_exact': True})
            print(json.dumps({'step': step, 'oracle_relative_reduction': rows[-1]['oracle_relative_reduction']}), flush=True)
            write(directory/'progress.json', {'root_step': step+1, 'completed_samples': len(rows), 'pid': os.getpid()})
            restore_rng(base_rng)
            env, obs = base_env, base_obs
        if (step+1) % 288 == 0:
            write(directory/'progress.json', {'root_step': step+1, 'completed_samples': len(rows), 'pid': os.getpid()})
    assert len(rows) == len(protocol['sample_steps'])
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    gain = 1.-sum(r['best_comfort_nonregressing_oracle_loss'] for r in rows)/sum(r['baseline_loss'] for r in rows)
    write(directory/'report.json', {'scope': __doc__, 'rows': rows, 'sampled_actual_oracle_reduction': gain,
          'passes_research_headroom_gate': gain >= protocol['minimum_sampled_headroom'],
          'baseline_reference_trajectory_sha256': summary['trajectory_sha256'],
          'all_baseline_root_and_sample_branches_exact': True,
          'terminal_storage_not_equal': True, 'deployable_full_month_gain_proven': False,
          'public_target_verified': False, 'submission_exported': False})


if __name__ == '__main__':
    main()
