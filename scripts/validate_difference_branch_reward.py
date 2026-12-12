#!/usr/bin/env python3
"""Validate reward metering for private difference-branch environment only.

Per-room occupancy labels remain grading inputs inside the environment. Never
send these labels, private geometry or future baseline states to a policy.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse
import random
import shutil
import numpy as np
import pandas as pd
from assess_predictive_trials import read,write,sha,episode,compare_inputs
from validate_endogenous_difference_branch import DeviceChannels,DifferenceField,command,load_raw
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.smart_control.proto import smart_control_reward_pb2 as pb
from smart_buildings.smart_control.utils import conversion_utils


def reward_vector(response):
    return np.asarray([response.agent_reward_value,-response.normalized_productivity_regret,
                       response.normalized_energy_cost,response.normalized_carbon_emission])


class FixedOccupancy:
    def __init__(self,rooms,counts): self.counts=dict(zip(rooms,counts))
    def average_zone_occupancy(self,zone_id,start,end): return float(self.counts[zone_id])


def metered_reward(devices,step,end,counts):
    """Official reward_info path, patched only with counterfactual physical mean."""
    sim=devices.sim; building=sim.building
    rooms=[z['vav_id'].replace('VAV_','room_') for z in devices.p.zones]
    original=building.get_zone_average_temps
    building.get_zone_average_temps=lambda:dict(zip(rooms,end))
    sim._current_timestamp=devices.initial_timestamp+pd.Timedelta((step+1)*sim.time_step_sec,unit='s')
    try: info=sim.reward_info(FixedOccupancy(rooms,counts))
    finally: building.get_zone_average_temps=original
    return reward_vector(devices.env.reward_function.compute_reward(info))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    d=parser.parse_args().directory;pr=read(d/'protocol.json')
    assert not (d/'report.json').exists()
    assert shutil.disk_usage(ROOT).free>=64*2**20
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    state=ROOT/pr['state_evidence'];sp=read(state/'protocol.json');sr=read(state/'report.json')
    assert sr['passes_frozen_state_gate'] and sha(state/'validation_errors.npz')==sr['errors_sha256']
    parent=read(ROOT/sp['multistep_protocol']);one=read(ROOT/sp['onestep_protocol'])
    ref=ROOT/parent['reference_profile'];_,meta,obs,base_reward=episode(ref,parent['options'],8640)
    base=load_raw(ref/'trajectory.npz')
    audit=ROOT/pr['occupancy_audit'];asm=read(audit/'summary.json');am=read(audit/'metadata.json')
    assert sha(audit/'diagnostics.npz')==asm['diagnostics_sha256']
    assert sha(audit/'metadata.json')==asm['metadata_sha256']
    assert all(sha(ROOT/f)==h for f,h in am['sources'].items())
    compare_inputs(meta,obs,ROOT/am['reference_profile'])
    raw_audit=load_raw(audit/'diagnostics.npz')
    random.seed(42);np.random.seed(42)
    config=ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env=load_hybrid_environment(config);env.metrics_path=None;env.reset(seed=42)
    p=AlignedBandPolicy(create_building_meta_data(env,config.parent),env.action_spec(),meta['config'],**parent['options'])
    devices=DeviceChannels(env,p);field=DifferenceField(devices.sim,p);sim=devices.sim
    rooms=[z['vav_id'].replace('VAV_','room_') for z in p.zones]
    assert rooms==am['zone_order']
    # Rebuild every original audited reward using original metered power, true
    # room means and occupancy. Timestamp and zone band come from official code.
    audited_errors=[]
    for t in range(len(raw_audit['reward'])):
        start=devices.initial_timestamp+pd.Timedelta((t+1)*sim.time_step_sec,unit='s')
        end=start+pd.Timedelta(sim.time_step_sec,unit='s')
        zones={}
        for i,z in enumerate(p.zones):
            v=sim.hvac.vavs[z['vav_id']];lo,hi=v.thermostat.get_setpoint_schedule().get_temperature_window(start)
            zones[rooms[i]]=pb.RewardInfo.ZoneRewardInfo(heating_setpoint_temperature=lo,cooling_setpoint_temperature=hi,
                zone_air_temperature=raw_audit['zone_temperature_end'][t,i],average_occupancy=raw_audit['zone_occupancy'][t,i])
        fan,cooling,pump,gas=raw_audit['actual_power_w'][t]
        info=pb.RewardInfo(start_timestamp=conversion_utils.pandas_to_proto_timestamp(start),end_timestamp=conversion_utils.pandas_to_proto_timestamp(end),
            zone_reward_infos=zones,air_handler_reward_infos={'ahu':pb.RewardInfo.AirHandlerRewardInfo(blower_electrical_energy_rate=fan,air_conditioning_electrical_energy_rate=cooling)},
            boiler_reward_infos={'hws':pb.RewardInfo.BoilerRewardInfo(pump_electrical_energy_rate=pump,natural_gas_heating_energy_rate=gas)})
        audited_errors.append(reward_vector(env.reward_function.compute_reward(info))-raw_audit['reward'][t])
    audited_errors=np.asarray(audited_errors)
    audit_exact=bool(np.array_equal(audited_errors,np.zeros_like(audited_errors)))
    print({'all8640_audited_reward_components_exact':audit_exact,'max':float(np.abs(audited_errors).max())},flush=True)
    temps=obs[:,p.t_indices]*p._zone_std+p._zone_mean
    errors=[];baseline_errors=[];rows=[]
    with np.load(state/'validation_errors.npz') as z: preds={k:z[k].copy() for k in z.files if k.endswith('_predicted_k')}
    for origin in sorted(parent['fit_origins']+parent['test_origins']):
        folder=ROOT/parent['result_root']/f'origin-{origin}';summary=read(folder/'summary.json')
        assert sha(folder/'excited.npz')==summary['branch_hashes']['excited']
        raw=load_raw(folder/'excited.npz');water=float(obs[origin,p.tw_idx]);local=[]
        predicted=preds[f'origin_{origin}_predicted_k']
        for j,end in enumerate(predicted):
            t=origin+j
            devices.evaluate(t,command(base,t),temps[t+1],float(obs[t,p.tw_idx]))
            baseline_errors.append(metered_reward(devices,t,temps[t+2],raw_audit['zone_occupancy'][t])-base_reward[t])
            start=temps[t+1] if j==0 else predicted[j-1]
            water=devices.evaluate(t,command(raw,j),start,water)[3]
            actual=metered_reward(devices,t,end,raw_audit['zone_occupancy'][t])
            local.append(actual-raw['reward'][j])
        local=np.asarray(local);errors.extend(local)
        rows.append({'kind':'multistep','origin':origin,'maximum_component_abs_error':float(np.abs(local).max()),'maximum_total_abs_error':float(np.abs(local[:,0]).max())})
    # The mean room temperature is invariant to within-room convection, so
    # an identity shuffle suffices only for these single-step mean targets.
    identity=np.arange(len(field.air))
    for t in one['sample_steps']:
        for scale in one['gain_scales']:
            folder=ROOT/one['result_root']/f'step-{t}-gain-{scale:g}';summary=read(folder/'summary.json')
            assert sha(folder/'trajectory.npz')==summary['trajectory_sha256'];raw=load_raw(folder/'trajectory.npz')
            start=raw['true_start_k'];end=raw['baseline_end_k'];field.reset()
            old=devices.evaluate(t,command(base,t),start,float(obs[t,p.tw_idx]))
            new=devices.evaluate(t,command(raw,0),start,float(obs[t,p.tw_idx]))
            predicted=end+field.advance(end,old,new,identity)
            error=metered_reward(devices,t,predicted,raw_audit['zone_occupancy'][t])-raw['reward'][0]
            errors.append(error)
            rows.append({'kind':'onestep','origin':t,'scale':scale,'maximum_component_abs_error':float(np.abs(error).max()),'maximum_total_abs_error':float(abs(error[0]))})
    error=np.asarray(errors);be=np.asarray(baseline_errors)
    passed=audit_exact and max(np.abs(error).max(),np.abs(be).max())<=pr['maximum_component_abs_error'] and np.sqrt(np.mean(error[:,0]**2))<=pr['maximum_total_rmse']
    np.savez_compressed(d/'reward_errors.npz',counterfactual_error=error,baseline_error=be,audited_error=audited_errors)
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    write(d/'report.json',{'scope':__doc__,'all8640_audited_reward_components_exact':audit_exact,'rows':rows,
         'maximum_counterfactual_component_error':float(np.abs(error).max()),'maximum_baseline_component_error':float(np.abs(be).max()),
         'counterfactual_total_rmse':float(np.sqrt(np.mean(error[:,0]**2))),'passes_frozen_reward_gate':bool(passed),
         'errors_sha256':sha(d/'reward_errors.npz'),'occupancy_is_environment_only_and_hvac_independent':True,
         'official_reward_timestamp_is_command_end_to_next_interval':True,'policy_full_observation_and_new_weather_geometries_not_qualified':True,
         'public_improvement_or_new_policy':False})
    print({'passes_frozen_reward_gate':bool(passed),'max_component_error':float(np.abs(error).max())},flush=True)


if __name__=='__main__':main()
