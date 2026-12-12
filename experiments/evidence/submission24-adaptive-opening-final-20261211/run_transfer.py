"""One coarse full-month paired experiment, using the unmodified official simulator."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import types
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(variant, building, weather, steps):
    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
    from absl import logging
    logging.set_verbosity(logging.ERROR)
    notebook = (ROOT / 'notebooks/23_candidate_startup_load.ipynb' if variant == '23' else OUT / 'candidate.ipynb')
    source_hash = digest(notebook)
    output = OUT / f'screen-{variant}-{building}-{weather}'
    if output.with_suffix('.json').exists():
        raise FileExistsError(output)
    nb = json.loads(notebook.read_text())
    module = types.ModuleType('controller_under_test')
    sys.modules[module.__name__] = module
    exec(compile(''.join(nb['cells'][2]['source']), str(notebook), 'exec'), module.__dict__)
    scenario = ROOT / f'smart_buildings/training_scenarios/{building}/{weather}/config.gin'
    random.seed(42)
    np.random.seed(42)
    started = time.monotonic()
    env = load_hybrid_environment(scenario)
    env.metrics_path = None
    meta = create_building_meta_data(env, scenario.parent)
    policy = module.make_policy(meta, env.action_spec())
    obs, _ = env.reset(seed=42)
    observations, actions, discrete, rewards = [obs.copy()], [], [], []
    official = env.reward_function.compute_reward
    def capture(info):
        response = official(info)
        rewards.append([response.agent_reward_value,
                        -response.normalized_productivity_regret,
                        response.normalized_energy_cost,
                        response.normalized_carbon_emission])
        return response
    env.reward_function.compute_reward = capture
    for tick in range(steps):
        command = policy.get_action(obs)
        a, d = command['continuous_action'], command['discrete_action']
        if not (a.dtype == np.float32 and d.dtype == np.int32
                and np.isfinite(a).all() and (np.abs(a) <= 1).all()
                and np.isin(d, [0, 1]).all()):
            raise ValueError(f'Invalid command at {tick}')
        obs, reward, terminated, truncated, _ = env.step(validate_action(command, env.action_spec()))
        if terminated or truncated or reward != rewards[-1][0]:
            raise ValueError(f'Unexpected termination or reward at {tick}')
        observations.append(obs.copy())
        actions.append(a.copy())
        discrete.append(d.copy())
        if (tick + 1) % 288 == 0:
            progress = dict(variant=variant, building=building, weather=weather,
                            steps=tick + 1, total_steps=steps,
                            elapsed_seconds=round(time.monotonic() - started, 1),
                            phase_zone_calls=getattr(policy, 'phase_load_zone_calls', 0))
            output.with_suffix('.progress.json').write_text(json.dumps(progress) + '\n')
            print(json.dumps(progress), flush=True)
    arrays = dict(observations=np.asarray(observations), actions=np.asarray(actions),
                  discrete=np.asarray(discrete), reward=np.asarray(rewards))
    r = arrays['reward']
    weights = np.asarray([env.reward_function.productivity_weight,
                          env.reward_function.energy_cost_weight,
                          env.reward_function.carbon_emission_weight])
    weights /= weights.sum()
    reconstructed = -np.sum(r[:, 1:] * weights, axis=1)
    # Returned reward floats can be rounded by the environment.
    if not np.allclose(r[:, 0], reconstructed, rtol=2.e-6, atol=1.e-7):
        raise ValueError('Weighted reward reconstruction differs')
    if digest(notebook) != source_hash:
        raise ValueError('Notebook changed during the experiment')
    np.savez_compressed(output.with_suffix('.npz'), **arrays)
    result = dict(variant=variant, pair=[building, weather], steps=steps, seed=42,
                  score=float(-r[:, 0].mean()),
                  components=(r[:, 1:].mean(axis=0) * weights).tolist(),
                  notebook_sha256=source_hash, scenario_sha256=digest(scenario),
                  runner_sha256=digest(Path(__file__)), raw_sha256=digest(output.with_suffix('.npz')),
                  elapsed_seconds=time.monotonic() - started,
                  phase_zone_calls=getattr(policy, 'phase_load_zone_calls', 0),
                  phase_matured_calls=getattr(policy, 'phase_load_matured_calls', 0),
                  phase_raw_sse=getattr(policy, 'phase_raw_squared_error', 0.),
                  phase_corrected_sse=getattr(policy, 'phase_corrected_squared_error', 0.),
                  arrival_expired_calls=getattr(policy, "arrival_expired_calls", 0), reserve_zone_calls=getattr(policy, "reserve_zone_calls", 0), public_score=False)
    output.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['23', 'combined'])
    parser.add_argument('building')
    parser.add_argument('weather')
    parser.add_argument('--steps', type=int, default=8640)
    args = parser.parse_args()
    run(args.variant, args.building, args.weather, args.steps)
