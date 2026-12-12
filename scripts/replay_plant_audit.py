#!/usr/bin/env python3
"""Replay v22 exactly while recording separate, privileged offline diagnostics.

Simulator fields and per-zone occupancy never enter get_action. Every original
observation, action and reward must reproduce exactly or the audit stops.
"""
import argparse
import hashlib
import importlib.metadata
import inspect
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    import numpy as np
    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
    from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
    from smart_buildings.smart_control.utils import conversion_utils, constants
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int)
    args = parser.parse_args()
    original_meta = json.loads((args.profile / 'metadata.json').read_text())
    original_summary = json.loads((args.profile / 'summary.json').read_text())
    for key, suffix in [('metadata', '.json'), ('trajectory', '.npz')]:
        if sha(args.profile / (key + suffix)) != original_summary[key + '_sha256']:
            raise ValueError('Reference artifact changed')
    if original_meta['python'] != sys.version:
        raise ValueError('Reference Python differs')
    for name, version in original_meta['packages'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError('Reference package differs: ' + name)
    for name, digest in original_meta['sources'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Reference source changed: ' + name)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Refuse to overwrite existing audit')
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(original_meta['seed'])
    np.random.seed(original_meta['seed'])
    config_path = ROOT / 'smart_buildings/training_scenarios' / original_meta['building'] / original_meta['weather'] / 'config.gin'
    env = load_hybrid_environment(config_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = create_building_meta_data(env, config_path.parent)
    policy = VacancyAwareThermalPolicy(meta, env.action_spec(), original_meta['config'], **original_meta['options'])
    zone_order = [z['vav_id'].replace('VAV_', 'room_') for z in policy.zones]
    n = len(zone_order)
    sim = env.building.simulator
    heater = sim.hvac.hot_water_system._heat_source
    if not heater.energy_balance or not hasattr(heater, '_burner_heat_rate'):
        raise ValueError('This audit requires an energy-balanced boiler')
    reward_meta = env.reward_function.json_metadata
    weights = env.reward_function.weights
    wp = weights['productivity_weight'] / sum(weights.values())
    we = weights['energy_cost_weight'] / sum(weights.values())
    wc = weights['carbon_emission_weight'] / sum(weights.values())
    capacity = constants.WATER_HEAT_CAPACITY * constants.WATER_DENSITY * heater._water_capacity
    obs, _ = env.reset(seed=original_meta['seed'])
    traces = {key: [] for key in ['reward', 'zone_temperature_start', 'zone_temperature_end',
              'zone_occupancy', 'zone_comfort_loss', 'controller_now', 'controller_free',
              'controller_theta', 'allocator_prediction', 'physical_prediction',
              'requested_lower', 'requested_upper', 'actual_power_w', 'heat_balance',
              'loss_components', 'model_power_w', 'water_target_k']}
    draw_rows = []
    apply_original = heater.apply_heat_draw

    def capture_draw(coil_heat_w, outside_temp, duration_s):
        before = heater._current_temperature
        result = apply_original(coil_heat_w, outside_temp, duration_s)
        after = heater._current_temperature
        loss = heater.compute_thermal_dissipation_rate(before, outside_temp)
        storage = capacity * (after - before) / duration_s
        burner = heater._burner_heat_rate
        if abs(burner - coil_heat_w - loss - storage) > 1e-5:
            raise ValueError('Boiler energy balance did not reconstruct')
        draw_rows.append([coil_heat_w, loss, storage, burner, before, after])
        return result

    heater.apply_heat_draw = capture_draw
    coefficient_cache = {}
    reward_original = env.reward_function.compute_reward

    def capture_reward(info):
        result = reward_original(info)
        if any(z not in info.zone_reward_infos for z in zone_order):
            raise ValueError('Zone mapping differs')
        zones = [info.zone_reward_infos[z] for z in zone_order]
        temperature = np.array([z.zone_air_temperature for z in zones])
        occupancy = np.array([z.average_occupancy for z in zones])
        deviation = np.maximum([z.heating_setpoint_temperature for z in zones] - temperature, 0.)
        deviation += np.maximum(temperature - [z.cooling_setpoint_temperature for z in zones], 0.)
        ref = reward_meta['productivity_deviation_ref']
        shortfall = np.where(deviation <= ref, deviation / ref, 1. + ((deviation - ref) / ref) ** 2)
        scale = reward_meta['max_productivity_personhour_usd'] / (reward_meta['max_productivity_personhour_usd'] - reward_meta['min_productivity_personhour_usd'])
        zone_loss = wp * scale * shortfall * occupancy / max(occupancy.sum(), 1e-12)
        fan = sum(z.blower_electrical_energy_rate for z in info.air_handler_reward_infos.values())
        cooling = sum(abs(z.air_conditioning_electrical_energy_rate) for z in info.air_handler_reward_infos.values())
        pump = sum(z.pump_electrical_energy_rate for z in info.boiler_reward_infos.values())
        gas = sum(z.natural_gas_heating_energy_rate for z in info.boiler_reward_infos.values())
        start = conversion_utils.proto_to_pandas_timestamp(info.start_timestamp)
        end = conversion_utils.proto_to_pandas_timestamp(info.end_timestamp)
        key = (start.floor('h').isoformat(), (end - start).total_seconds())
        if key not in coefficient_cache:
            em = env.reward_function._electricity_energy_cost
            gm = env.reward_function._natural_gas_energy_cost
            ep, gp = em.cost(start, end, 1.), gm.cost(start, end, 1.)
            ec, gc = em.carbon(start, end, 1.), gm.carbon(start, end, 1.)
            cost_max = ep * reward_meta['max_electricity_rate'] + gp * reward_meta['max_natural_gas_rate']
            carbon_max = ec * reward_meta['max_electricity_rate'] + gc * reward_meta['max_natural_gas_rate']
            coefficient_cache[key] = (we * ep / cost_max + wc * ec / carbon_max,
                                      we * gp / cost_max + wc * gc / carbon_max)
        electricity_coefficient, gas_coefficient = coefficient_cache[key]
        heat = draw_rows[-1]
        power = [fan, cooling, pump, gas]
        components = np.array([zone_loss.sum(), fan * electricity_coefficient,
                               cooling * electricity_coefficient, pump * electricity_coefficient,
                               heat[0] * gas_coefficient, heat[1] * gas_coefficient,
                               heat[2] * gas_coefficient])
        if abs(components.sum() + result.agent_reward_value) > 2e-6:
            raise ValueError('Detailed reward decomposition differs')
        traces['reward'].append([result.agent_reward_value, -result.normalized_productivity_regret,
                                 result.normalized_energy_cost, result.normalized_carbon_emission])
        traces['zone_temperature_end'].append(temperature)
        traces['zone_occupancy'].append(occupancy)
        traces['zone_comfort_loss'].append(zone_loss)
        traces['actual_power_w'].append(power)
        traces['loss_components'].append(components)
        return result

    env.reward_function.compute_reward = capture_reward
    allocation_original = policy._allocate
    allocation_trace = {}

    def capture_allocation(ctrl, inds, now, free, lower, upper, tw, oat):
        result = allocation_original(ctrl, inds, now, free, lower, upper, tw, oat)
        allocation_trace['prediction'][inds] = free if result is None else result[5]
        allocation_trace['lower'][inds] = lower
        allocation_trace['upper'][inds] = upper
        return result

    policy._allocate = capture_allocation
    used = {Path(inspect.getsourcefile(c)).resolve() for c in type(policy).__mro__ if c is not object}
    used.update(p.resolve() for p in (ROOT / 'smart_buildings').rglob('*.py') if '/learning/' not in str(p))
    used.update([config_path, ROOT / 'configs/frozen_adaptive_champion.json', Path(__file__).resolve()])
    identities = {str(p.relative_to(ROOT)): sha(p) for p in used}
    metadata = {'reference_profile': str(args.profile), 'reference_trajectory_sha256': original_summary['trajectory_sha256'],
                'zone_order': zone_order, 'actual_power_columns': ['fan', 'cooling', 'water_pump', 'gas_burner'],
                'heat_balance_columns': ['coil_draw_w', 'standing_loss_w', 'tank_storage_change_w', 'burner_w', 'before_k', 'after_k'],
                'loss_component_columns': ['comfort', 'fan', 'cooling', 'water_pump', 'coil_draw', 'standing_loss', 'tank_storage_change'],
                'model_power_columns': ['fan', 'cooling_cop3', 'cooling_cop3_5', 'coil'],
                'sources': identities, 'policy_input_scope': 'Original participant metadata and observations only; all privileged fields are offline diagnostics',
                'python': sys.version, 'reward_metadata': reward_meta}
    write_json(args.output / 'metadata.json', metadata)
    started = time.monotonic()
    # NpzFile re-decompresses an entire member for each subscript. Materialize
    # once so exact per-step comparisons do not repeatedly inflate 30 days.
    with np.load(args.profile / 'trajectory.npz', allow_pickle=False) as archive:
        expected = {name: archive[name] for name in ('observations', 'actions', 'discrete', 'reward')}
        steps = args.steps or len(expected['actions'])
        if steps > len(expected['actions']):
            raise ValueError('Requested prefix exceeds reference')
        for i in range(steps):
            if not np.array_equal(obs, expected['observations'][i]):
                raise ValueError(f'Observed state differs at{i}')
            allocation_trace.update({k: np.full(n, np.nan) for k in ['prediction', 'lower', 'upper']})
            temperatures = sim.building.get_zone_average_temps()
            traces['zone_temperature_start'].append([temperatures[z] for z in zone_order])
            action = policy.get_action(obs)
            if not (np.array_equal(action['continuous_action'], expected['actions'][i]) and np.array_equal(action['discrete_action'], expected['discrete'][i])):
                raise ValueError(f'Action differs at{i}')
            now, free = policy.diagnostic['now'], policy.diagnostic['free']
            g, supply, coil = policy._physical(action, obs, now)
            b = policy.theta[:, 1] / 1000.
            predicted = (free + b * (coil + g * supply)) / (1. + b * g)
            fan, cooling_thermal = 0., 0.
            for ctrl, inds in zip(policy.ahu_controllers, policy.groups):
                flow = g[inds] / 1206.
                if not flow.sum():
                    continue
                a = action['continuous_action']
                pressure = max(200., 1000. * (float(a[ctrl['pressure_idx']]) + 1.))
                recirc = min(.7, (float(a[ctrl['recirc_idx']]) + 1.) / 2.)
                mixed = recirc * np.dot(flow, now[inds]) / flow.sum() + (1. - recirc) * float(obs[ctrl['oat_idx']])
                fan += flow.sum() * pressure * (2. - recirc) / .9
                cooling_thermal += float(np.sum(g[inds] * np.maximum(mixed - supply[inds], 0.)))
            for key, value in [('controller_now', now.copy()), ('controller_free', free.copy()),
                               ('controller_theta', policy.theta.copy()), ('physical_prediction', predicted),
                               ('allocator_prediction', allocation_trace['prediction'].copy()),
                               ('requested_lower', allocation_trace['lower'].copy()), ('requested_upper', allocation_trace['upper'].copy()),
                               ('model_power_w', [fan, cooling_thermal / 3., cooling_thermal / 3.5, float(coil.sum())])]:
                traces[key].append(value)
            obs, reward, term, trunc, _ = env.step(validate_action(action, env.action_spec()))
            traces['water_target_k'].append(heater._supply_water_temperature_setpoint)
            if len(draw_rows) != i + 1 or not np.array_equal(obs, expected['observations'][i + 1]) or not np.array_equal(traces['reward'][-1], expected['reward'][i]):
                raise ValueError(f'Instrumentation altered the original rollout at{i}')
            if (i + 1) % 288 == 0:
                write_json(args.output / 'progress.json', {'steps': i + 1, 'pid': os.getpid(), 'exact_replay_so_far': True, 'elapsed_s': time.monotonic() - started})
                print(json.dumps({'steps': i + 1, 'exact_replay_so_far': True}), flush=True)
            if term or trunc:
                if i + 1 != steps:
                    raise ValueError('Unexpected termination')
        traces['heat_balance'] = draw_rows
    if any(sha(ROOT / name) != digest for name, digest in identities.items()):
        raise ValueError('Used source changed during audit')
    temporary = args.output / 'diagnostics.npz.tmp'
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **traces)
    temporary.replace(args.output / 'diagnostics.npz')
    actual = np.asarray(traces['zone_temperature_end'])
    prediction = np.asarray(traces['physical_prediction'])
    summary = {'steps': steps, 'full_horizon': steps == 8640, 'exact_observations_actions_rewards': True,
               'score': float(-np.asarray(traces['reward'])[:, 0].mean()),
               'mean_loss_components': dict(zip(metadata['loss_component_columns'], np.asarray(traces['loss_components']).mean(0).tolist())),
               'next_temperature_rmse_k': float(np.sqrt(np.mean((actual - prediction) ** 2))),
               'elapsed_s': time.monotonic() - started, 'diagnostics_sha256': sha(args.output / 'diagnostics.npz'),
               'metadata_sha256': sha(args.output / 'metadata.json')}
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
