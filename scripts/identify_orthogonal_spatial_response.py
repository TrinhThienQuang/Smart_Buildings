"""Generate matched orthogonal actuations and assess a frozen spatial response model."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import importlib.metadata
import random
import shutil
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import hadamard
from assess_predictive_trials import ROOT, read, write, sha, episode
from diagnose_two_channel_spatial_response import canonical_channels
from oracle_branch_runtime import clone_environment, capture_rng, restore_rng
from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy

DIRECTORY = ROOT / 'experiments/evidence/v45-orthogonal-spatial-20261211'


def design(pr, origin):
    n = pr['pulse_steps']
    rng = np.random.default_rng(pr['design_seed'] + origin)
    rows = rng.permutation(n)
    columns = 1 + rng.permutation(n - 1)[:78]
    signs = hadamard(n)[np.ix_(rows, columns)].astype(float)
    np.testing.assert_array_equal(signs.T @ signs, n * np.eye(78))
    return np.vstack((signs, np.zeros((pr['tail_steps'] + pr['sensor_flush_steps'], 78))))


def action_for(policy, pr, signs):
    a = np.zeros(policy.n_continuous, np.float32)
    d = np.ones(policy.n_discrete, np.int32)
    for ctrl in policy.ahu_controllers:
        a[ctrl['recirc_idx']] = .4
        a[ctrl['pressure_idx']] = -.8
        a[ctrl['temp_idx']] = 1.
    a[policy.water_pressure_idx] = a[policy.water_temp_idx] = 1.
    a[policy.valve_indices] = 2 * (pr['valve_base'] + pr['valve_amplitude'] * signs[:39]) - 1
    dampers = [z['damper_idx'] for z in policy.zones]
    a[dampers] = 2 * (pr['damper_base'] + pr['damper_amplitude'] * signs[39:]) - 1
    assert np.isfinite(a).all() and abs(a).max() <= 1
    return {'continuous_action': a, 'discrete_action': d}


def svals(matrix):
    norms = np.linalg.norm(matrix, axis=0)
    singular = np.linalg.svd(matrix / np.where(norms > 0, norms, 1.), compute_uv=False)
    return {'rank': int((singular >= .001 * singular[0]).sum()) if singular[0] else 0,
            'ratio': float(singular[-1] / singular[0]) if singular[0] else 0.}


def collect(env, policy, pr, origin, obs, expected, exogenous):
    signals = design(pr, origin)
    initial = capture_rng()
    h = pr['pulse_steps'] + pr['tail_steps']
    branches = []
    folder = DIRECTORY / f'origin-{origin}'
    folder.mkdir()
    for name in ('baseline', 'excited'):
        restore_rng(initial)
        branch = clone_environment(env)
        observations, actions, discrete, rewards = [obs.copy()], [], [], []
        for j, signs in enumerate(signals):
            action = action_for(policy, pr, signs if name == 'excited' else np.zeros(78))
            out, reward, terminal, truncated, _ = branch.step(validate_action(action, branch.action_spec()))
            assert not terminal and not truncated and np.isfinite(out).all() and np.isfinite(reward)
            np.testing.assert_array_equal(out[exogenous], expected[origin+j+1, exogenous])
            observations.append(out.copy())
            actions.append(action['continuous_action'])
            discrete.append(action['discrete_action'])
            rewards.append(reward)
        observations = np.stack(observations)
        temps = observations[:, policy.t_indices].astype(float) * policy._zone_std + policy._zone_mean
        channels = [canonical_channels(policy, {'continuous_action': actions[j], 'discrete_action': discrete[j]},
                                       observations[j], temps[j+1], temps[j+2]) for j in range(h)]
        np.savez_compressed(folder / f'{name}.npz', observations=observations, actions=actions, discrete=discrete,
                            rewards=rewards)
        indices = list(policy.valve_indices) + [z['damper_idx'] for z in policy.zones]
        branches.append((np.asarray(actions, dtype=float)[:h, indices], np.array(channels).reshape(h, 78),
                         temps[2:h+2]))
        del branch
    restore_rng(initial)
    x, q, y = (excited - baseline for baseline, excited in zip(*branches))
    np.savez_compressed(folder / 'response.npz', command_delta=x, heat_delta_w=q, room_delta_k=y)
    n = pr['pulse_steps']
    metrics = {'command': svals(x[:n]), 'forcing': svals(q[:n]),
               'sha256': {p.name: sha(p) for p in sorted(folder.glob('*.npz'))}}
    write(folder / 'summary.json', metrics)
    print(origin, metrics['command'], metrics['forcing'], flush=True)
    return x, y, metrics


def fit(train, spatial):
    coefficients = []
    for z in range(39):
        designs, targets = [], []
        cols = list(range(78)) if spatial else [z, 39+z]
        for x, y in train:
            previous = np.r_[0., 0., y[:, z]]
            designs.append(np.column_stack((previous[1:-1], previous[:-2], x[:, cols])))
            targets.append(y[:, z])
        features = np.vstack(designs)
        scale = np.sqrt((features**2).mean(0))
        scale = np.where(scale > 0, scale, 1.)
        norm = features / scale
        weights = np.linalg.solve(norm.T @ norm + .001 * len(norm) * np.eye(len(scale)),
                                  norm.T @ np.concatenate(targets))
        coefficients.append(weights / scale)
    return np.stack(coefficients)


def predict(x, coefficients, spatial):
    prior, older = np.zeros(39), np.zeros(39)
    values = []
    for commands in x:
        forcing = coefficients[:, 2:] @ commands if spatial else (
            coefficients[:, 2] * commands[:39] + coefficients[:, 3] * commands[39:])
        current = coefficients[:, 0] * prior + coefficients[:, 1] * older + forcing
        values.append(current)
        older, prior = prior, current
    return np.stack(values)


def assess(train, x, y, gate):
    metrics, saved = {}, {}
    for name, spatial in [('own', False), ('spatial', True)]:
        coef = fit(train, spatial)
        pred = predict(x, coef, spatial)
        assert np.isfinite(pred).all()
        error = pred - y
        saved[name+'_coefficients'] = coef
        saved[name+'_predicted_k'] = pred
        metrics[name] = dict(rmse_k=float(np.sqrt((error**2).mean())),
                             p95_k=float(np.quantile(abs(error), .95)),
                             worst_room_p95_k=float(np.quantile(abs(error), .95, axis=0).max()))
    np.savez_compressed(DIRECTORY / 'test_predictions.npz', **saved)
    m = metrics['spatial']
    gain = 1 - m['rmse_k'] / metrics['own']['rmse_k']
    coverage = float((np.max(abs(y), axis=0) > .1).mean())
    metrics.update(relative_gain=gain, coverage=coverage, passes=bool(
        gain >= gate['minimum_relative_rmse_reduction_vs_own'] and m['rmse_k'] <= gate['maximum_rmse_k']
        and m['p95_k'] <= gate['maximum_absolute_p95_k'] and m['worst_room_p95_k'] <= gate['maximum_worst_room_p95_k']
        and coverage >= gate['minimum_fraction_rooms_with_peak_over_0_10_k']))
    return metrics


def main():
    manifest = read(DIRECTORY / 'manifest.json')
    def verify_sources():
        assert all(sha(ROOT / key) == digest for key, digest in manifest.items())
    verify_sources()
    pr = read(DIRECTORY / 'protocol.json')
    parent = read(ROOT / pr['parent'])
    ref = ROOT / parent['reference_profile']
    _, meta, expected, reward = episode(ref, parent['options'], 8640)
    assert meta['python'] == sys.version and all(importlib.metadata.version(k) == v for k,v in meta['packages'].items())
    assert shutil.disk_usage(ROOT).free >= 8 * 2**30
    with np.load(ref / 'trajectory.npz', allow_pickle=False) as data:
        recorded_actions, recorded_discrete = data['actions'], data['discrete']
    random.seed(pr['seed'])
    np.random.seed(pr['seed'])
    config = ROOT / 'smart_buildings/training_scenarios' / meta['building'] / meta['weather'] / 'config.gin'
    env = load_hybrid_environment(config)
    env.metrics_path = None
    obs, _ = env.reset(seed=pr['seed'])
    metadata = create_building_meta_data(env, config.parent)
    policy = AlignedBandPolicy(metadata, env.action_spec(), meta['config'], **parent['options'])
    names = metadata['observation_field_names']
    exogenous = [i for i,n in enumerate(names) if n.startswith(('hod_', 'dow_')) or 'outside_air_temperature' in n
                 or n in ('comfort_mode_now', 'comfort_mode_soon', 'num_occupants')]
    assert len(policy.zones) == 39 and len(exogenous) > 3
    train, rows, forecast = [], {}, None
    for t in range(pr['test_origin'] + 1):
        np.testing.assert_array_equal(obs, expected[t])
        if t in pr['fit_origins'] or t == pr['test_origin']:
            assert shutil.disk_usage(ROOT).free >= 8 * 2**30
            x, y, metrics = collect(env, policy, pr, t, obs, expected, exogenous)
            rows[t] = metrics
            if t in pr['fit_origins']:
                train.append((x, y))
                if t == max(pr['fit_origins']) and any(r[k]['rank'] < 78 for r in rows.values() for k in ('command','forcing')):
                    break
            else:
                forecast = assess(train, x, y, pr['forecast_gate'])
        a = policy.get_action(obs)
        np.testing.assert_array_equal(a['continuous_action'], recorded_actions[t])
        np.testing.assert_array_equal(a['discrete_action'], recorded_discrete[t])
        obs, rew, term, trunc, _ = env.step(validate_action(a, env.action_spec()))
        assert not term and not trunc and rew == reward[t, 0]
        np.testing.assert_array_equal(obs, expected[t+1])
        if t % 100 == 0:
            print('verified root step', t, flush=True)
    verify_sources()
    write(DIRECTORY / 'report.json', dict(rows=rows, forecast=forecast, public_target_verified=False,
          room_order=[z['vav_id'] for z in policy.zones], root_and_exogenous_checks=True,
          passed_fit_rank_gate=all(rows[t][k]['rank']==78 for t in pr['fit_origins'] for k in ('command','forcing'))))
    print(forecast, flush=True)


if __name__ == '__main__':
    main()
