#!/usr/bin/env python3
"""Replay saved V35 commands through isolated device methods, without a step.

This verifies the inferred heat equation for given matured room/water inputs;
it does not reproduce the original branch's hidden field or fit any model.
The fresh local boiler temperature is set to the recorded sensor value solely
to evaluate the device equations at identical inputs. Official source and all
stored V35 artifacts remain unchanged.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import collections
import numpy as np
from assess_predictive_trials import read,write,sha,episode
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data,validate_action
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.smart_control.simulator import constants


def main():
    d=ROOT/'experiments/evidence/v35-controlled-excitation-20261211';pr=read(d/'protocol.json')
    assert all(sha(ROOT/p)==h for p,h in pr['sources'].items())
    reference=ROOT/pr['reference_profile'];_,m,_,_=episode(reference,pr['options'],8640)
    config=ROOT/'smart_buildings/training_scenarios'/m['building']/m['weather']/'config.gin'
    env=load_hybrid_environment(config);env.metrics_path=None;env.reset(seed=42)
    metadata=create_building_meta_data(env,config.parent)
    policy=AlignedBandPolicy(metadata,env.action_spec(),m['config'],**pr['options'])
    sim=env.building.simulator;hvac=sim.hvac;hws=hvac.hot_water_system
    rows=[];all_errors=[]
    for origin in sorted(pr['fit_origins']+pr['test_origins']):
        folder=ROOT/pr['result_root']/f'origin-{origin}';sm=read(folder/'summary.json')
        for name in ('baseline','excited'):
            path=folder/f'{name}.npz';assert sha(path)==sm['branch_hashes'][name]
            with np.load(path,allow_pickle=False) as z:raw={k:z[k] for k in z.files}
            obs=raw['observations'];temperature=obs[:,policy.t_indices]*policy._zone_std+policy._zone_mean
            errors=[]
            for j in range(pr['horizon_steps']):
                action={'continuous_action':raw['actions'][j],'discrete_action':raw['discrete'][j]}
                action=validate_action(action,env.action_spec())
                request=env._create_action_request(env._format_action(action,env._action_names))
                env.building.request_action(request)
                hws._heat_source._current_temperature=float(obs[j,policy.tw_idx])
                avg={z['vav_id'].replace('VAV_','room_'):float(temperature[j+1,i]) for i,z in enumerate(policy.zones)}
                for i,z in enumerate(policy.zones):
                    hvac.vavs[z['vav_id']].update_settings(float(temperature[j+1,i]),env.current_simulation_timestamp)
                recirc=sim._recirculation_temps(avg)
                outside=float(obs[j,policy.ahu_controllers[0]['oat_idx']])
                supply=hvac.air_handler.get_supply_air_temp(recirc,outside)
                hws.reset_demand()
                for v in hvac.vavs.values():hws.add_demand(v.reheat_flow_factor)
                demanded=collections.defaultdict(float)
                for v in hvac.vavs.values():demanded[v.air_handler.device_id()]+=v.unrestricted_flow_rate_demand
                for v in hvac.vavs.values():
                    value=demanded[v.air_handler.device_id()]
                    v.supply_air_flow_ratio=min(1.,v.air_handler.max_air_flow_rate/value) if value>0. else 1.
                device=[]
                for i,z in enumerate(policy.zones):
                    v=hvac.vavs[z['vav_id']];ts=supply[v.air_handler.device_id()]
                    coil=v.compute_reheat_energy_rate(ts,hws.supply_water_temperature_sensor)
                    g=v.flow_rate_demand*constants.AIR_DENSITY*constants.AIR_HEAT_CAPACITY
                    device.append(coil+g*(ts-temperature[j+2,i]))
                g,ts,coil=policy._physical(action,obs[j],temperature[j+1])
                inferred=coil+g*(ts-temperature[j+2])
                errors.append(inferred-np.asarray(device))
            errors=np.asarray(errors);all_errors.append(errors)
            rows.append({'origin':origin,'branch':name,'net_heat_rmse_w':float(np.sqrt(np.mean(errors**2))),
                         'maximum_abs_error_w':float(np.max(np.abs(errors))),
                         'per_room_rmse_w':np.sqrt(np.mean(errors**2,axis=0)).tolist()})
    errors=np.concatenate(all_errors)
    result={'scope':__doc__,'rows':rows,'all_net_heat_rmse_w':float(np.sqrt(np.mean(errors**2))),
            'all_maximum_abs_error_w':float(np.max(np.abs(errors))),
            'sources':{**pr['sources'],str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))},
            'uses_isolated_device_methods_not_original_hidden_field':True,
            'model_refitted_or_gate_changed':False,'public_target_verified':False}
    write(d/'heat_forcing_device_diagnosis.json',result)
    print({k:result[k] for k in ('all_net_heat_rmse_w','all_maximum_abs_error_w')})


if __name__=='__main__':main()
