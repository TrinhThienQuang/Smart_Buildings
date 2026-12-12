"""Final frozen notebook24 checks in an isolated, project-pinned local runtime."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ['MPLCONFIGDIR'] = '/tmp/smart-buildings-final24-mpl'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time
import types
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / 'notebooks/24_submit_adaptive_opening.ipynb'
sys.path.insert(0, str(ROOT))
STEPS = 8640
CASES = [('building_train_8', 'phoenix_4'), ('building_train_7', 'fairbanks_7')]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(index):
    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
    from absl import logging
    logging.set_verbosity(logging.ERROR)
    building, weather = CASES[index]
    result_path = OUT / f'{building}-{weather}.json'
    if result_path.exists():
        raise FileExistsError('Preserve the completed result')
    frozen = sha(NOTEBOOK)
    nb = json.loads(NOTEBOOK.read_text())
    module = types.ModuleType('final24_under_test')
    sys.modules[module.__name__] = module
    exec(compile(''.join(nb['cells'][2]['source']), str(NOTEBOOK), 'exec'), module.__dict__)
    reference = ROOT / f'results/vacancy-thermal-20261208/full-{building}-{weather}'
    meta = json.loads((reference / 'metadata.json').read_text())
    summary = json.loads((reference / 'summary.json').read_text())
    assert sha(reference / 'trajectory.npz') == summary['trajectory_sha256']
    assert meta['seed'] == 42 and summary['steps'] == STEPS
    with np.load(reference / 'trajectory.npz', allow_pickle=False) as data:
        base_obs, base_reward = data['observations'], data['reward']
    random.seed(42)
    np.random.seed(42)
    started = time.monotonic()
    scenario = ROOT / f'smart_buildings/training_scenarios/{building}/{weather}/config.gin'
    env = load_hybrid_environment(scenario)
    env.metrics_path = None
    facing = create_building_meta_data(env, scenario.parent)
    policy = module.make_policy(facing, env.action_spec())
    obs, _ = env.reset(seed=42)
    np.testing.assert_array_equal(obs, base_obs[0])
    exogenous = [i for i, name in enumerate(facing['observation_field_names'])
                 if name.startswith(('hod_', 'dow_'))
                 or name in ('num_occupants', 'comfort_mode_now', 'comfort_mode_soon')
                 or 'outside_air_temperature' in name]
    observations, actions, discrete, rewards = [obs.copy()], [], [], []
    official_reward = env.reward_function.compute_reward
    def capture(info):
        response = official_reward(info)
        rewards.append([response.agent_reward_value, -response.normalized_productivity_regret,
                        response.normalized_energy_cost, response.normalized_carbon_emission])
        return response
    env.reward_function.compute_reward = capture
    for step in range(STEPS):
        action = policy.get_action(obs)
        a, d = action['continuous_action'], action['discrete_action']
        assert a.dtype == np.float32 and d.dtype == np.int32
        assert a.shape == (facing['n_continuous_action'],) and d.shape == (facing['n_discrete_action'],)
        assert np.isfinite(a).all() and (np.abs(a) <= 1).all() and np.isin(d, [0, 1]).all()
        obs, value, term, trunc, _ = env.step(validate_action(action, env.action_spec()))
        assert len(rewards) == step+1 and value == rewards[-1][0]
        assert not ((term or trunc) and step+1 < STEPS)
        np.testing.assert_array_equal(obs[exogenous], base_obs[step+1, exogenous])
        observations.append(obs.copy())
        actions.append(a.copy())
        discrete.append(d.copy())
        if (step+1) % 864 == 0:
            progress = dict(pair=[building, weather], steps=step+1, total_steps=STEPS,
                            elapsed_seconds=round(time.monotonic()-started, 1))
            result_path.with_suffix('.progress.json').write_text(json.dumps(progress)+'\n')
            print(json.dumps(progress), flush=True)
    rewards = np.asarray(rewards)
    weights = np.asarray([meta['weights'][k] for k in
                          ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
    weights /= weights.sum()
    assert np.isfinite(rewards).all()
    np.testing.assert_allclose(rewards[:, 0], -rewards[:, 1:]@weights, rtol=2.e-6, atol=1.e-7)
    assert sha(NOTEBOOK) == frozen
    np.savez_compressed(result_path.with_suffix('.npz'), observations=observations,
                        actions=actions, discrete=discrete, reward=rewards)
    score, baseline = float(-rewards[:, 0].mean()), float(-base_reward[:, 0].mean())
    result = dict(pair=[building, weather], steps=STEPS, seed=42, score=score,
                  baseline_v22=baseline, relative_gain_vs_v22=1-score/baseline,
                  components=(rewards[:, 1:].mean(0)*weights).tolist(),
                  component_deltas=((rewards[:, 1:].mean(0)-base_reward[:, 1:].mean(0))*weights).tolist(),
                  elapsed_seconds=time.monotonic()-started,
                  notebook_sha256=frozen, raw_sha256=sha(result_path.with_suffix('.npz')),
                  baseline_sha256=sha(reference/'trajectory.npz'), scenario_sha256=sha(scenario),
                  runner_sha256=sha(Path(__file__)),
                  python=sys.version, environment=str(Path(sys.prefix).resolve()),
                  packages={p:importlib.metadata.version(p) for p in meta['packages']},
                  identical_initial_and_exogenous=True,
                  attendance_expired_calls=policy.arrival_expired_calls,
                  reserve_zone_calls=policy.reserve_zone_calls, public_score=False)
    result_path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]))
