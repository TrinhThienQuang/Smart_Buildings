#!/usr/bin/env python3
"""Record causal observations/actions and separate simulator diagnostics.

Hidden physical fields are for offline diagnosis only, never policy inputs.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    from google.protobuf.json_format import MessageToDict
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
    from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantPolicy
    from smart_buildings.learning.efficient_adaptive_policy import EfficientAdaptivePolicy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--building', required=True)
    parser.add_argument('--weather', required=True)
    parser.add_argument('--steps', type=int, default=8640)
    parser.add_argument('--policy', default='champion')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reward-inputs', action='store_true', help='Save verbose simulator reward inputs for diagnosis')
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    config = ROOT / 'smart_buildings/training_scenarios' / args.building / args.weather / 'config.gin'
    env = load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, config.parent)
    cfg = json.loads((ROOT / 'configs/frozen_adaptive_champion.json').read_text())
    if args.policy == 'champion':
        policy = AdaptivePlantPolicy(meta, env.action_spec(), cfg)
    elif args.policy == 'pressure_reset':
        policy = EfficientAdaptivePolicy(meta, env.action_spec(), cfg)
    else:
        from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
        policy = ThermalLoadPolicy(meta, env.action_spec(), cfg, variant=args.policy)
    sim = env.building.simulator
    vavs = list(sim.hvac.vavs)
    responses, reward_inputs = [], []
    original = env.reward_function.compute_reward
    def capture(info):
        result = original(info)
        responses.append([result.agent_reward_value, -result.normalized_productivity_regret,
                          result.normalized_energy_cost, result.normalized_carbon_emission])
        if args.reward_inputs:
            reward_inputs.append(MessageToDict(info, preserving_proto_field_name=True))
        return result
    env.reward_function.compute_reward = capture
    obs, _ = env.reset(seed=42)
    observations, actions, discrete, actual_temps, flows = [obs.copy()], [], [], [], []
    args.output.mkdir(parents=True, exist_ok=True)
    def default(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, set): return sorted(value)
        return str(value)
    metadata = dict(meta, building=args.building, weather=args.weather, policy=args.policy,
                    seed=42, config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                    weights=env.reward_function.weights, diagnostic_vav_order=vavs,
                    python=sys.version,
                    packages={p: importlib.metadata.version(p) for p in ('numpy','scipy','numba','pandas','gin-config','gymnasium')},
                    source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (ROOT/'smart_buildings/learning').glob('*.py')})
    (args.output/'source').mkdir(exist_ok=True)
    for name in ('smart_buildings/learning/thermal_load_policy.py',
                 'smart_buildings/learning/adaptive_plant_policy.py', 'scripts/profile_controller.py'):
        (args.output/'source'/Path(name).name).write_bytes((ROOT/name).read_bytes())
    metadata['simulator_sha256'] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'smart_buildings').rglob('*.py')
        if '/learning/' not in str(p)}
    metadata['plant_config'] = cfg
    (args.output/'metadata.json').write_text(json.dumps(metadata, default=default))
    started = time.monotonic()
    for step in range(args.steps):
        action = policy.get_action(obs)
        if not np.isfinite(action['continuous_action']).all() or np.max(np.abs(action['continuous_action'])) > 1:
            raise ValueError('Invalid raw action')
        obs, reward, term, trunc, _ = env.step(validate_action(action, env.action_spec()))
        observations.append(obs.copy())
        actions.append(action['continuous_action'].copy())
        discrete.append(action['discrete_action'].copy())
        zone_temps = sim.building.get_zone_average_temps()
        room_areas = {z: len(c) for z, c in sim.building.room_dict.items()}
        temps = []
        for vid in vavs:
            zones = [z for z in sim.hvac.get_zones_for_vav(vid) if z in zone_temps]
            temps.append(sum(zone_temps[z]*room_areas[z] for z in zones)/sum(room_areas[z] for z in zones))
        actual_temps.append(temps)
        flows.append([sim.hvac.vavs[v].flow_rate_demand for v in vavs])
        if (step+1) % 288 == 0 or step+1 == args.steps:
            np.savez_compressed(args.output/'trajectory.npz', observations=observations,
                                actions=actions, discrete=discrete, reward=responses,
                                diagnostic_actual_temperature=actual_temps, diagnostic_flow=flows)
            if args.reward_inputs:
                (args.output/'reward_inputs.json').write_text(json.dumps(reward_inputs))
            print(json.dumps({'steps': step+1, 'score': abs(np.asarray(responses)[:,0].mean()),
                              'elapsed_s': round(time.monotonic()-started, 1)}), flush=True)
        if term or trunc: break
    if step+1 != args.steps: raise ValueError('Incomplete episode')
    r = np.asarray(responses)
    weights = env.reward_function.weights
    components = r[:,1:].mean(0)*[weights['productivity_weight'], weights['energy_cost_weight'], weights['carbon_emission_weight']]/sum(weights.values())
    if not np.isclose(components.sum(), abs(r[:,0].mean()), rtol=1e-6, atol=1e-9):
        raise ValueError('Reward reconstruction failed')
    summary = {'building': args.building, 'weather': args.weather, 'policy': args.policy,
               'steps': step+1, 'seed': 42, 'score': abs(r[:,0].mean()),
               'comfort_loss': components[0], 'energy_loss': components[1], 'carbon_loss': components[2],
               'elapsed_s': time.monotonic()-started, 'full_horizon': step+1 == 8640,
               'trajectory_sha256': hashlib.sha256((args.output/'trajectory.npz').read_bytes()).hexdigest(),
               'metadata_sha256': hashlib.sha256((args.output/'metadata.json').read_bytes()).hexdigest()}
    (args.output/'summary.json').write_text(json.dumps(summary, default=default, indent=2))


if __name__ == '__main__':
    main()
