#!/usr/bin/env python3
"""Private matched-state environment validation, never a submitted predictor.

Only baseline future states live in this environment. Candidate future sensors
are loaded for grading after all candidate states have been generated. No
reward or full observation compatibility is claimed by this temperature test.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import collections
import importlib.metadata
import random
import shutil
import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu
from assess_predictive_trials import read, write, sha, episode
from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.smart_control.simulator import constants


class DeviceChannels:
    """Actual device methods at supplied current physical inputs; no field step."""
    def __init__(self, env, policy):
        self.env, self.p = env, policy
        self.sim = env.building.simulator
        self.hws = self.sim.hvac.hot_water_system
        self.initial_timestamp = self.sim.current_timestamp
        assert self.hws.energy_balance

    def evaluate(self, step, command, start, water):
        sim, env, p, hws = self.sim, self.env, self.p, self.hws
        timestamp = self.initial_timestamp + pd.Timedelta(step*sim.time_step_sec, unit='s')
        sim._current_timestamp = timestamp
        env.building.request_action(env._create_action_request(env._format_action(command, env._action_names)))
        hws._heat_source._current_temperature = float(water)
        avg = {z['vav_id'].replace('VAV_', 'room_'):float(start[i]) for i,z in enumerate(p.zones)}
        for i,z in enumerate(p.zones):
            sim.hvac.vavs[z['vav_id']].update_settings(float(start[i]), timestamp)
        oat = sim._weather_controller.get_current_temp(timestamp)
        supply = sim.hvac.air_handler.get_supply_air_temp(sim._recirculation_temps(avg), oat)
        hws.reset_demand(); sim.hvac.air_handler.reset_demand()
        demanded = collections.defaultdict(float)
        for v in sim.hvac.vavs.values():
            hws.add_demand(v.reheat_flow_factor)
            demanded[v.air_handler.device_id()] += v.unrestricted_flow_rate_demand
        for v in sim.hvac.vavs.values():
            total = demanded[v.air_handler.device_id()]
            v.supply_air_flow_ratio = min(1., v.air_handler.max_air_flow_rate/total) if total>0 else 1.
        coil, g, ts, all_coil = [], [], [], 0.
        for z in p.zones:
            v = sim.hvac.vavs[z['vav_id']]
            temp = supply[v.air_handler.device_id()]
            heat = v.compute_reheat_energy_rate(temp, water)
            all_coil += heat
            active = v.damper_setting>0 and v.max_air_flow_rate>0
            coil.append(heat if active else 0.)
            g.append(v.flow_rate_demand*constants.AIR_DENSITY*constants.AIR_HEAT_CAPACITY if active else 0.)
            ts.append(temp)
            if v.flow_rate_demand>0: v.air_handler.add_demand(v.flow_rate_demand)
        # Follow the official return-temperature calculation and default draw.
        hws.return_water_temperature_sensor = sim._calculate_return_water_temperature_from_reheat(all_coil, ts)
        hws.apply_heat_draw(oat, sim.time_step_sec)
        return np.asarray(coil), np.asarray(g), np.asarray(ts), float(hws.supply_water_temperature_sensor)


class DifferenceField:
    """Endogenous HVAC source difference, baseline exogenous field cancels."""
    def __init__(self, sim, policy):
        self.s = s = sim._solver
        self.order = np.asarray([sim._coupled_vavs.index(z['vav_id']) for z in policy.zones])
        self.inverse = np.argsort(self.order)
        self.q = s._sensed[self.order]
        self.pc = self.q.T.tocsc()
        self.pa = s._applied[:, self.order]
        self.lu = splu(s.matrix(sim._weather_controller.get_air_convection_coefficient(sim.current_timestamp)), permc_spec='MMD_AT_PLUS_A')
        self.reset()

    def reset(self):
        self.air = np.zeros(len(self.s._solved)); self.mass = self.air.copy()

    def room_delta(self): return np.asarray(self.q@self.air)

    def advance(self, baseline_end, old, new, permutation):
        c0,g0,t0,_ = old; c1,g1,t1,_ = new; s = self.s
        forcing = s._capacitance_rate*self.air+s._mass_coupling*self.mass
        forcing += self.pc@(c1-c0)
        forcing += self.pa@(g1*t1-g0*t0-(g1-g0)*baseline_end)
        uncoupled = self.lu.solve(forcing)
        air = s._add_air_side(self.lu, uncoupled, g1[self.inverse], np.zeros(len(g1)))
        self.mass = s._mass_retained*self.mass+s._mass_gained*air
        self.air = air[permutation]
        return self.room_delta()


def command(raw, j):
    return {'continuous_action':raw['actions'][j].copy(), 'discrete_action':raw['discrete'][j].copy()}


def load_raw(path):
    with np.load(path, allow_pickle=False) as z: return {k:z[k] for k in z.files}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--directory', type=Path, required=True)
    directory = parser.parse_args().directory; protocol = read(directory/'protocol.json')
    assert not (directory/'report.json').exists(), 'Do not overwrite a completed assessment'
    assert shutil.disk_usage(ROOT).free>=64*2**20
    assert all(sha(ROOT/f)==h for f,h in protocol['sources'].items())
    parent = read(ROOT/protocol['multistep_protocol'])
    one = read(ROOT/protocol['onestep_protocol'])
    assert sha(ROOT/protocol['multistep_protocol'])==protocol['multistep_protocol_sha256']
    assert sha(ROOT/protocol['onestep_protocol'])==protocol['onestep_protocol_sha256']
    reference = ROOT/parent['reference_profile']
    _,meta,obs,_ = episode(reference,parent['options'],8640)
    assert meta['python']==sys.version
    assert all(importlib.metadata.version(k)==v for k,v in meta['packages'].items())
    base = load_raw(reference/'trajectory.npz')
    random.seed(parent['seed']); np.random.seed(parent['seed'])
    config = ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env = load_hybrid_environment(config); env.metrics_path=None; env.reset(seed=parent['seed'])
    p = AlignedBandPolicy(create_building_meta_data(env,config.parent),env.action_spec(),meta['config'],**parent['options'])
    sim = env.building.simulator; devices = DeviceChannels(env,p); field = DifferenceField(sim,p)
    building = sim.building
    flat = np.arange(building.temp.size,dtype=float).reshape(building.temp.shape)
    reverse = np.full(building.temp.size,-1,dtype=int); reverse[field.s._solved]=np.arange(len(field.s._solved))
    origins = sorted(parent['fit_origins']+parent['test_origins']); horizon=parent['horizon_steps']
    required = set(one['sample_steps'])
    for origin in origins: required.update(range(origin,origin+horizon))
    mappings = {}
    for t in range(max(required)+1):
        labels = flat.copy()
        building.convection_simulator.apply_convection(building.room_dict,labels)
        if t in required:
            mapping=reverse[labels.ravel()[field.s._solved].astype(int)]
            assert (mapping>=0).all(); mappings[t]=mapping
    temps=obs[:,p.t_indices]*p._zone_std+p._zone_mean
    rows=[]; allerrors=[]; watererrors=[]; outputs={}
    for origin in origins:
        folder=ROOT/parent['result_root']/f'origin-{origin}'; summary=read(folder/'summary.json')
        assert all(sha(folder/f'{name}.npz')==summary['branch_hashes'][name] for name in ('baseline','excited'))
        # Candidate command tape has no candidate future physical-state inputs.
        with np.load(folder/'excited.npz',allow_pickle=False) as z:
            actions,discrete=z['actions'].copy(),z['discrete'].copy()
        raw={'actions':actions,'discrete':discrete}
        field.reset(); water=float(obs[origin,p.tw_idx]); predicted=[]; waters=[]; basewater=[]
        for j in range(horizon):
            t=origin+j
            old=devices.evaluate(t,command(base,t),temps[t+1],float(obs[t,p.tw_idx]))
            new=devices.evaluate(t,command(raw,j),temps[t+1]+field.room_delta(),water)
            predicted.append(temps[t+2]+field.advance(temps[t+2],old,new,mappings[t]))
            water=new[3]; waters.append(water); basewater.append(old[3]-obs[t+1,p.tw_idx])
        # Only now load the future candidate sensors as assessment targets.
        target=load_raw(folder/'excited.npz')['observations']
        actual=target[2:horizon+2,p.t_indices]*p._zone_std+p._zone_mean
        error=np.asarray(predicted)-actual; we=np.asarray(waters)-target[1:horizon+1,p.tw_idx]
        allerrors.append(error); watererrors.extend(we); watererrors.extend(basewater)
        rows.append({'kind':'multistep','origin':origin,'steps':horizon,'rmse_k':float(np.sqrt(np.mean(error**2))),
                     'maximum_abs_error_k':float(np.max(np.abs(error))), 'maximum_water_error_k':float(np.max(np.abs(we)))})
        outputs[f'origin_{origin}_predicted_k']=np.asarray(predicted)
        outputs[f'origin_{origin}_error_k']=error
        print(rows[-1],flush=True)
        write(directory/'progress.json',{'pid':os.getpid(),'rows':rows})
    for step in one['sample_steps']:
        for scale in one['gain_scales']:
            folder=ROOT/one['result_root']/f'step-{step}-gain-{scale:g}'
            summary=read(folder/'summary.json'); assert sha(folder/'trajectory.npz')==summary['trajectory_sha256']
            raw=load_raw(folder/'trajectory.npz')
            field.reset()
            start=raw['true_start_k']; end=raw['baseline_end_k']
            old=devices.evaluate(step,command(base,step),start,float(obs[step,p.tw_idx]))
            new=devices.evaluate(step,command(raw,0),start,float(obs[step,p.tw_idx]))
            pred=end+field.advance(end,old,new,mappings[step])
            error=pred-raw['true_end_k']; allerrors.append(error[None,:])
            we=new[3]-raw['observations'][1,p.tw_idx]; watererrors.append(we)
            rows.append({'kind':'onestep','origin':step,'scale':scale,'steps':1,'rmse_k':float(np.sqrt(np.mean(error**2))),
                         'maximum_abs_error_k':float(np.max(np.abs(error))),'maximum_water_error_k':float(abs(we))})
    error=np.concatenate(allerrors); watererror=np.asarray(watererrors)
    passed=np.sqrt(np.mean(error**2))<=protocol['maximum_temperature_rmse_k'] and np.max(np.abs(error))<=protocol['maximum_temperature_abs_error_k'] and np.max(np.abs(watererror))<=protocol['maximum_water_abs_error_k']
    np.savez_compressed(directory/'validation_errors.npz',**outputs,pooled_temperature_error_k=error,water_error_k=watererror)
    assert all(sha(ROOT/f)==h for f,h in protocol['sources'].items())
    write(directory/'report.json',{'scope':__doc__,'rows':rows,'pooled_temperature_rmse_k':float(np.sqrt(np.mean(error**2))),
          'maximum_temperature_abs_error_k':float(np.max(np.abs(error))), 'maximum_water_abs_error_k':float(np.max(np.abs(watererror))),
          'passes_frozen_state_gate':bool(passed),'candidate_future_sensors_used_only_after_generation':True,
          'actual_device_methods_and_endogenous_candidate_start_and_water':True,'errors_sha256':sha(directory/'validation_errors.npz'),
          'reward_and_full_observation_compatibility_verified':False,'deployable_predictor_or_public_improvement':False})
    print({'passes_frozen_state_gate':bool(passed),'rmse_k':float(np.sqrt(np.mean(error**2)))},flush=True)


if __name__=='__main__': main()
