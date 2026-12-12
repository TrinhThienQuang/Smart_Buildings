#!/usr/bin/env python3
"""Verify saved algebraic candidates with isolated actual device methods.

No thermal field is stepped. Same recorded room/water inputs and canonical
device power methods independently check the energy objective and commands.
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
import pandas as pd
from scipy.sparse.linalg import splu
from assess_predictive_trials import read,write,sha,episode
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.smart_control.simulator import constants


def main():
    d=ROOT/'experiments/evidence/v38-temperature-preserving-energy-20261211';pr=read(d/'protocol.json');r=read(d/'report.json')
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    assert sha(ROOT/pr['parent_protocol'])==pr['parent_protocol_sha256']
    parent=read(ROOT/pr['parent_protocol']);ref=ROOT/parent['reference_profile']
    _,meta,obs,reward=episode(ref,parent['options'],8640)
    with np.load(ref/'trajectory.npz') as z:base_a,base_d=z['actions'],z['discrete']
    assert sha(d/'candidate_commands.npz')==r['commands_sha256']
    with np.load(d/'candidate_commands.npz') as z:results={k:z[k] for k in z.files}
    np.testing.assert_array_equal(results['steps'],parent['sample_steps'])
    config=ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env=load_hybrid_environment(config);env.metrics_path=None;env.reset(seed=42)
    p=AlignedBandPolicy(create_building_meta_data(env,config.parent),None,meta['config'],**parent['options'])
    sim=env.building.simulator;hws=sim.hvac.hot_water_system;s=sim._solver
    order=[sim._coupled_vavs.index(z['vav_id']) for z in p.zones];sense=s._sensed[order]
    lu=splu(s.matrix(sim._weather_controller.get_air_convection_coefficient(sim.current_timestamp)),permc_spec='MMD_AT_PLUS_A')
    for name,source in [('bc',sense.T.toarray()),('ba',s._applied[:,order].toarray())]:
        calculated=np.asarray(sense@np.hstack([lu.solve(source[:,j:j+8]) for j in range(0,len(order),8)]))
        np.testing.assert_allclose(calculated,results[name],rtol=1e-12,atol=1e-15)
    bc,ba=results['bc'],results['ba'];weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    rm=env.reward_function.json_metadata;em=env.reward_function._electricity_energy_cost;gm=env.reward_function._natural_gas_energy_cost
    verified=[]
    for k,step in enumerate(parent['sample_steps']):
        oldfolder=ROOT/parent['result_root']/f'step-{step}-gain-1';sm=read(oldfolder/'summary.json');assert sm['step']==step
        assert sha(oldfolder/'trajectory.npz')==sm['trajectory_sha256']
        with np.load(oldfolder/'trajectory.npz') as z:start,target,free=z['true_start_k'],z['baseline_end_k'],z['no_hvac_end_k']
        command0={'continuous_action':base_a[step].copy(),'discrete_action':base_d[step].copy()}
        command1={'continuous_action':results['actions'][k],'discrete_action':results['discrete'][k]}
        assert np.isfinite(command1['continuous_action']).all() and np.max(np.abs(command1['continuous_action']))<=1.
        np.testing.assert_array_equal(command0['discrete_action'][:p.water_discrete_idx],command1['discrete_action'][:p.water_discrete_idx])
        for ctrl in p.ahu_controllers:
            for key in ['temp_idx','recirc_idx']:
                assert command0['continuous_action'][ctrl[key]]==command1['continuous_action'][ctrl[key]]
        assert command0['continuous_action'][p.water_temp_idx]==command1['continuous_action'][p.water_temp_idx]
        tw=float(obs[step,p.tw_idx]);oat=float(obs[step,p.ahu_controllers[0]['oat_idx']]);meter_oat=float(obs[step+1,p.ahu_controllers[0]['oat_idx']])
        timestamp=sim.current_timestamp+pd.Timedelta(step*sim.time_step_sec,unit='s');end=timestamp+pd.Timedelta(sim.time_step_sec,unit='s')
        ep,gp=em.cost(timestamp,end,1.),gm.cost(timestamp,end,1.);eb,gb=em.carbon(timestamp,end,1.),gm.carbon(timestamp,end,1.)
        costmax=ep*rm['max_electricity_rate']+gp*rm['max_natural_gas_rate'];carbonmax=eb*rm['max_electricity_rate']+gb*rm['max_natural_gas_rate']
        ec=weights[1]*ep/costmax+weights[2]*eb/carbonmax;gc=weights[1]*gp/costmax+weights[2]*gb/carbonmax
        values=[];parts=[]
        for command in [command0,command1]:
            env.building.request_action(env._create_action_request(env._format_action(command,env._action_names)))
            hws._heat_source._current_temperature=tw
            avg={z['vav_id'].replace('VAV_','room_'):float(start[i]) for i,z in enumerate(p.zones)}
            for i,z in enumerate(p.zones):sim.hvac.vavs[z['vav_id']].update_settings(float(start[i]),env.current_simulation_timestamp)
            start_returns=sim._recirculation_temps(avg);supply=sim.hvac.air_handler.get_supply_air_temp(start_returns,oat)
            hws.reset_demand();sim.hvac.air_handler.reset_demand()
            for v in sim.hvac.vavs.values():hws.add_demand(v.reheat_flow_factor)
            demanded=collections.defaultdict(float)
            for v in sim.hvac.vavs.values():demanded[v.air_handler.device_id()]+=v.unrestricted_flow_rate_demand
            for v in sim.hvac.vavs.values():
                total=demanded[v.air_handler.device_id()];v.supply_air_flow_ratio=min(1.,v.air_handler.max_air_flow_rate/total) if total>0 else 1.
            g=[];ts=[];coils=[];gas_coil=0.
            for i,z in enumerate(p.zones):
                v=sim.hvac.vavs[z['vav_id']];airtemp=supply[v.air_handler.device_id()]
                coil=v.compute_reheat_energy_rate(airtemp,tw);gas_coil+=coil
                active=bool(command['discrete_action'][p.ahu_controllers[next(j for j,inds in enumerate(p.groups) if i in inds)]['run_discrete_idx']])
                g.append(v.flow_rate_demand*constants.AIR_DENSITY*constants.AIR_HEAT_CAPACITY if active else 0.)
                ts.append(airtemp);coils.append(coil if active else 0.)
                v.air_handler.add_demand(v.flow_rate_demand)
            g,ts,coils=np.asarray(g),np.asarray(ts),np.asarray(coils)
            fan=sim.hvac.air_handler.compute_intake_fan_energy_rate()+sim.hvac.air_handler.compute_exhaust_fan_energy_rate()
            end_avg={z['vav_id'].replace('VAV_','room_'):float(target[i]) for i,z in enumerate(p.zones)}
            end_returns=sim._recirculation_temps(end_avg)
            cooling=abs(sim.hvac.air_handler.compute_cooling_electrical_energy_rate(end_returns,meter_oat))
            pump=hws.compute_pump_power();hws.apply_heat_draw(oat,sim.time_step_sec,coil_heat_w=gas_coil)
            gas=hws._heat_source._burner_heat_rate
            values.append(float(ec*(fan+cooling+pump)+gc*gas));parts.append((g,ts,coils))
        g0,ts0,c0=parts[0];calibrated=target-bc@c0-ba@(g0*(ts0-target))
        g1,ts1,c1=parts[1];pred=np.linalg.solve(np.eye(len(target))+ba*g1[None,:],calibrated+bc@c1+ba@(g1*ts1))
        error=float(np.max(np.abs(pred-target)))
        assert error<=pr['maximum_quantized_temperature_error_k']
        assert abs(values[0]-r['rows'][k]['baseline_energy_loss'])<2e-6
        assert abs(values[1]-r['rows'][k]['candidate_energy_loss'])<2e-6
        assert values[1]<=values[0]+2e-6
        verified.append({'step':step,'baseline_device_energy':values[0],'candidate_device_energy':values[1],
                         'device_temperature_error_k':error})
    loss=sum(row['baseline_total_loss'] for row in r['rows'])
    gain=sum(v['baseline_device_energy']-v['candidate_device_energy'] for v in verified)/loss
    assert abs(gain-r['sampled_total_headroom_fraction'])<1e-5
    assert not r['passes_fixed_headroom_gate'] and gain<pr['minimum_sampled_total_headroom']
    write(d/'independent_verification.json',{'verifier_sha256':sha(Path(__file__)),'all_sources_reference_and_candidate_hashes_verified':True,
        'true_source_matrices_independently_rebuilt':True,'all_commands_valid_and_topology_SAT_recirc_water_target_preserved':True,
        'all20pairs_verified_with_actual_device_methods_no_thermal_step':True,'rows':verified,
        'device_based_sampled_headroom_fraction':gain,'fixed5percent_gate_failed':True,
        'no_actual_reward_or_terminal_fabric_equality_proven':True,'public_target_verified':False})
    print({'device_based_headroom':gain,'max_room_temperature_difference':max(x['device_temperature_error_k'] for x in verified)})


if __name__=='__main__':main()
