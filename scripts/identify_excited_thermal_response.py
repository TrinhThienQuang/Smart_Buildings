#!/usr/bin/env python3
"""Isolated controlled-excitation identification; no deployable model or gain.

Matched local branches use prerecorded future baseline commands, unavailable
at a real forecast origin. Conditional response fitting uses heat reconstructed
from commands and matured participant temperature/water observations. This is
an offline forcing experiment, not an absolute forecast or MPC qualification.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import importlib.metadata
import json
import random
import shutil
import numpy as np
from scipy.optimize import nnls
from assess_predictive_trials import read, write, sha, episode, assert_reward_reconstruction
from oracle_branch_runtime import clone_environment, capture_rng, restore_rng
from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


def features(heat_kw, time_constants):
    """Stable zero-state impulse-response bank; output k sees forcing only<=k."""
    decay = np.exp(-1./np.asarray(time_constants, dtype=float))
    state = np.zeros((heat_kw.shape[1], len(decay)))
    rows = []
    for heat in heat_kw:
        state = decay*state+(1.-decay)*heat[:, None]
        rows.append(state.copy())
    return np.asarray(rows)


def fit_response(xs, ys, ridge):
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    gains = []
    for i in range(x.shape[1]):
        design = np.vstack((x[:, i], np.sqrt(ridge)*np.eye(x.shape[2])))
        target = np.r_[y[:, i], np.zeros(x.shape[2])]
        gains.append(nnls(design, target)[0])
    return np.asarray(gains)


def arx_response(heat_kw, theta):
    current = np.zeros(heat_kw.shape[1]); previous = current.copy(); old_q = current.copy()
    rows = []
    for q in heat_kw:
        new = (1.+theta[:, 0])*current-theta[:, 0]*previous+theta[:, 1]*(q-old_q)
        rows.append(new.copy()); previous, current, old_q = current, new, q
    return np.asarray(rows)


def stats(errors):
    error = np.concatenate(errors)
    return {'rmse_k': float(np.sqrt(np.mean(error**2))),
            'absolute_p95_k': float(np.quantile(np.abs(error), .95)),
            'worst_room_absolute_p95_k': float(np.quantile(np.abs(error), .95, axis=0).max())}


def assess(directory, protocol):
    data = []
    for origin in sorted(protocol['fit_origins']+protocol['test_origins']):
        folder = ROOT/protocol['result_root']/f'origin-{origin}'
        sm = read(folder/'summary.json')
        assert sha(folder/'response.npz') == sm['response_sha256']
        with np.load(folder/'response.npz', allow_pickle=False) as z:
            q, response, theta = z['heat_kw_delta'], z['sensor_temperature_delta_k'], z['origin_arx_theta']
        data.append({'origin': origin, 'x': features(q, protocol['time_constants_steps']),
                     'y': response, 'arx': arx_response(q, theta)})
    train = [r for r in data if r['origin'] in protocol['fit_origins']]
    test = [r for r in data if r['origin'] in protocol['test_origins']]
    gains = fit_response([r['x'] for r in train], [r['y'] for r in train], protocol['ridge'])
    rows = []
    for r in data:
        pred = np.einsum('tzm,zm->tz', r['x'], gains)
        row = {'origin': r['origin'], 'split': 'fit' if r['origin'] in protocol['fit_origins'] else 'test',
               'identified': stats([pred-r['y']]), 'frozen_origin_arx': stats([r['arx']-r['y']]),
               'peak_response_k_min_median_max': np.quantile(np.max(np.abs(r['y']), axis=0), [0., .5, 1.]).tolist(),
               'excited_room_fraction': float(np.mean(np.max(np.abs(r['y']), axis=0)>=protocol['gate']['minimum_peak_response_k']))}
        rows.append(row)
    identified = stats([np.einsum('tzm,zm->tz', r['x'], gains)-r['y'] for r in test])
    original = stats([r['arx']-r['y'] for r in test])
    improvement = 1.-identified['rmse_k']/max(original['rmse_k'], 1e-12)
    gate = protocol['gate']
    passed = (identified['rmse_k'] <= gate['maximum_test_rmse_k']
              and identified['absolute_p95_k'] <= gate['maximum_test_absolute_p95_k']
              and identified['worst_room_absolute_p95_k'] <= gate['maximum_worst_room_p95_k']
              and improvement >= gate['minimum_rmse_reduction_vs_arx']
              and all(r['excited_room_fraction']>=gate['minimum_excited_room_fraction'] for r in rows))
    np.savez_compressed(directory/'research_model.npz', gains_k_per_kw=gains,
                        time_constants_steps=np.asarray(protocol['time_constants_steps']))
    write(directory/'assessment.json', {'scope': __doc__, 'rows': rows,
          'test_identified': identified, 'test_frozen_origin_arx': original,
          'test_rmse_reduction_vs_arx': improvement, 'passes_conditional_response_gate': bool(passed),
          'research_model_sha256': sha(directory/'research_model.npz'),
          'absolute_forecast_or_deployable_gain_proven': False,
          'data_excitation_is_not_established_as_sole_cause_of_prior_failure': True,
          'public_target_verified': False, 'submission_exported': False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args(); directory = args.directory
    assert shutil.disk_usage(ROOT).free >= 8*2**30, 'Preserve 8GiB disk guard'
    protocol = read(directory/'protocol.json')
    assert all(sha(ROOT/p)==h for p,h in protocol['sources'].items())
    assert not (directory/'assessment.json').exists()
    receipt = read(ROOT/protocol['clone_receipt'])
    assert receipt['exact_observation_action_reward_parity'] and receipt['global_rng_unchanged_by_clone']
    assert all(sha(ROOT/p)==h for p,h in receipt['sources'].items())
    reference = ROOT/protocol['reference_profile']
    ref_summary = read(reference/'summary.json')
    _, rm, _, _ = episode(reference, protocol['options'], 8640)
    assert rm['python'] == sys.version
    assert all(importlib.metadata.version(k)==v for k,v in rm['packages'].items())
    with np.load(reference/'trajectory.npz', allow_pickle=False) as z:
        expected = {k:z[k] for k in ('observations','actions','discrete','reward')}
    random.seed(protocol['seed']); np.random.seed(protocol['seed'])
    scenario = ROOT/'smart_buildings/training_scenarios'/rm['building']/rm['weather']/'config.gin'
    env = load_hybrid_environment(scenario); env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    metadata = create_building_meta_data(env, scenario.parent)
    def default(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,set):return sorted(v)
        return str(v)
    assert json.loads(json.dumps(metadata,default=default))==rm['meta']
    policy = AlignedBandPolicy(metadata,env.action_spec(),rm['config'],**protocol['options'])
    weights = np.array([rm['weights'][k] for k in ['productivity_weight','energy_cost_weight','carbon_emission_weight']]);weights/=weights.sum()
    exogenous=[i for i,n in enumerate(metadata['observation_field_names']) if n.startswith(('hod_','dow_')) or n in ('num_occupants','comfort_mode_now','comfort_mode_soon') or 'outside_air_temperature' in n]
    origins = sorted(protocol['fit_origins']+protocol['test_origins'])
    obs,_=env.reset(seed=protocol['seed']); completed=[]
    for step in range(max(origins)+1):
        np.testing.assert_array_equal(obs,expected['observations'][step])
        action=policy.get_action(obs)
        np.testing.assert_array_equal(action['continuous_action'],expected['actions'][step])
        np.testing.assert_array_equal(action['discrete_action'],expected['discrete'][step])
        if step in origins:
            assert shutil.disk_usage(ROOT).free >= 8*2**30, 'Preserve 8GiB disk guard'
            folder=ROOT/protocol['result_root']/f'origin-{step}';folder.mkdir(parents=True,exist_ok=False)
            root_rng=capture_rng(); branches={}
            horizon=protocol['horizon_steps']; simulation_steps=horizon+2
            prbs=np.random.default_rng(protocol['excitation_seed']+step).choice(
                protocol['valve_scales'],size=(int(np.ceil(protocol['excitation_steps']/protocol['hold_steps'])),len(policy.zones)))
            for name in ('baseline','excited'):
                restore_rng(root_rng); clone=clone_environment(env)
                observations=[obs.copy()]; actions=[]; discrete=[]; responses=[]
                original=clone.reward_function.compute_reward
                def capture(info):
                    r=original(info);responses.append([r.agent_reward_value,-r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission]);return r
                clone.reward_function.compute_reward=capture
                for j in range(simulation_steps):
                    command={'continuous_action':expected['actions'][step+j].copy(),
                             'discrete_action':expected['discrete'][step+j].copy()}
                    if name=='excited' and j<protocol['excitation_steps']:
                        scales=prbs[j//protocol['hold_steps']]
                        valves=(command['continuous_action'][policy.valve_indices].astype(float)+1.)/2.
                        command['continuous_action'][policy.valve_indices]=2.*valves*scales-1.
                    out,reward,terminal,truncated,_=clone.step(validate_action(command,clone.action_spec()))
                    assert not terminal and not truncated
                    np.testing.assert_array_equal(out[exogenous],expected['observations'][step+j+1,exogenous])
                    if name=='baseline':
                        np.testing.assert_array_equal(out,expected['observations'][step+j+1]);assert reward==expected['reward'][step+j,0]
                    observations.append(out.copy());actions.append(command['continuous_action']);discrete.append(command['discrete_action'])
                observations=np.asarray(observations);actions=np.asarray(actions);discrete=np.asarray(discrete);responses=np.asarray(responses)
                assert_reward_reconstruction(responses,weights)
                if name=='baseline':np.testing.assert_array_equal(responses,expected['reward'][step:step+simulation_steps])
                np.savez_compressed(folder/f'{name}.npz',observations=observations,actions=actions,discrete=discrete,reward=responses)
                temperature=observations[:,policy.t_indices]*policy._zone_std+policy._zone_mean
                heat=[]
                for j in range(horizon):
                    cmd={'continuous_action':actions[j],'discrete_action':discrete[j]}
                    g,supply,coil=policy._physical(cmd,observations[j],temperature[j+1])
                    heat.append((coil+g*(supply-temperature[j+2]))/1000.)
                branches[name]={'temperature':temperature[2:horizon+2], 'heat_kw':np.asarray(heat)}
                del clone
            np.savez_compressed(folder/'response.npz',
                heat_kw_delta=branches['excited']['heat_kw']-branches['baseline']['heat_kw'],
                sensor_temperature_delta_k=branches['excited']['temperature']-branches['baseline']['temperature'],
                origin_arx_theta=policy.theta.copy(),prbs_valve_scales=prbs)
            write(folder/'summary.json',{'origin':step,'horizon_steps':horizon,'simulation_steps':simulation_steps,
                'baseline_branch_exact':True,'exogenous_match_all_branches':True,
                'response_sha256':sha(folder/'response.npz'),
                'branch_hashes':{name:sha(folder/f'{name}.npz') for name in ('baseline','excited')}})
            completed.append(step);restore_rng(root_rng)
            print(json.dumps({'origin':step,'completed_origins':completed}),flush=True)
        obs,reward,terminal,truncated,_=env.step(validate_action(action,env.action_spec()))
        np.testing.assert_array_equal(obs,expected['observations'][step+1])
        assert reward==expected['reward'][step,0] and not terminal and not truncated
        if (step+1)%288==0 or step in origins:
            write(directory/'progress.json',{'root_step':step+1,'completed_origins':completed,'pid':os.getpid()})
    assert completed==origins
    assert all(sha(ROOT/p)==h for p,h in protocol['sources'].items())
    assess(directory,protocol)
    write(directory/'completion.json',{'all_root_steps_and_baseline_branches_exact':True,
          'all_exogenous_branch_inputs_exact':True,'baseline_root_steps':max(origins)+1,
          'branch_simulation_steps':len(origins)*2*(protocol['horizon_steps']+2),
          'no_model_control_or_submission':True,'reference_trajectory_sha256':ref_summary['trajectory_sha256']})


if __name__=='__main__':main()
