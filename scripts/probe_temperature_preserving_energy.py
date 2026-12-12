#!/usr/bin/env python3
"""Privileged one-step energy headroom at unchanged next-room temperatures.

Uses actual geometry and an observed no-HVAC counterfactual. Neither is an
implementable policy input. Fabric heat at the end can differ; no full-month
bound, actual reward gain or submission qualification follows from this study.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse
import shutil
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
from assess_predictive_trials import read,write,sha,episode
from diagnose_two_channel_spatial_response import canonical_channels
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


def end_temperature(bc,ba,free,g,supply,coil):
    return np.linalg.solve(np.eye(len(free))+ba*g[None,:],free+bc@coil+ba@(g*supply))


class AllocationProblem:
    def __init__(self,bc,ba,free,target,start,tw,oat_start,oat_end,groups,recirc,setpoint,
                 fan_efficiency,cop,water_coeff,kv,pump_efficiency,electric_coefficient,
                 gas_coefficient,standing_loss):
        self.bc,self.ba=bc,ba
        self.inverse_bc=np.linalg.inv(bc)
        self.free,self.target,self.start=free,target,start
        self.tw,self.oat_start,self.oat_end=tw,oat_start,oat_end
        self.groups,self.recirc,self.setpoint=groups,recirc,setpoint
        self.fan_efficiency,self.cop=fan_efficiency,cop
        self.water_coeff,self.kv=water_coeff,kv
        self.pump_efficiency=pump_efficiency
        self.ec,self.gc=electric_coefficient,gas_coefficient
        self.standing_loss=standing_loss

    def air(self,flow):
        supply=np.zeros(len(flow));pressure=[];fan=cooling=0.
        for j,inds in enumerate(self.groups):
            f=flow[inds];total=f.sum()
            p=float(np.clip(500.*f.max()**2,200.,2000.));pressure.append(p)
            mixed=self.recirc[j]*np.dot(f,self.start[inds])/total+(1.-self.recirc[j])*self.oat_start[j]
            supply[inds]=min(self.setpoint[j],mixed)
            fan+=total*p*(2.-self.recirc[j])/self.fan_efficiency[j]
            # Reward meters compressor work using END return temperature.
            meter_mixed=self.recirc[j]*np.dot(f,self.target[inds])/total+(1.-self.recirc[j])*self.oat_end[j]
            cooling+=max(meter_mixed-self.setpoint[j],0.)*1207.2*total/self.cop[j]
        return 1207.2*flow,supply,np.asarray(pressure),fan,cooling

    def required_coils(self,flow):
        g,supply,_,_,_=self.air(flow)
        return self.inverse_bc@(self.target-self.free-self.ba@(g*(supply-self.target)))

    def pump_reset(self,coil,supply):
        nominal=np.maximum(coil,0.)/np.maximum(self.water_coeff*np.sqrt(20.)*(self.tw-supply),1e-12)
        peak=float(nominal.max(initial=0.))
        if peak<=1e-12:return np.zeros(len(coil)),0.,0.
        pressure=max(.001,20.*peak**2)
        valve=nominal/np.sqrt(pressure/20.)
        water_flow=float(np.sum(self.kv*valve))*np.sqrt(pressure)/3600.
        power=water_flow*pressure*1e5/self.pump_efficiency
        return valve,pressure,power

    def cost(self,flow):
        g,supply,pressure,fan,cooling=self.air(flow)
        coil=self.required_coils(flow)
        _,_,pump=self.pump_reset(coil,supply)
        return self.ec*(fan+cooling+pump)+self.gc*(coil.sum()+self.standing_loss)

    def constraints(self,flow):
        g,supply,pressure,_,_=self.air(flow)
        coil=self.required_coils(flow)
        water=self.water_coeff*np.sqrt(20.)*np.maximum(self.tw-supply,0.)
        discharge=g*np.maximum(min(self.tw,308.15)-supply,0.)
        floor=np.concatenate([flow[inds]-.1*2*np.sqrt(pressure[j]/2000.) for j,inds in enumerate(self.groups)])
        shared=np.array([(20.-flow[inds].sum())/20. for inds in self.groups])
        return np.r_[coil/10000.,(water-coil)/10000.,(discharge-coil)/10000.,floor,shared]

    def optimize(self,baseline_flow,maxiter,ftol):
        scale=max(self.cost(baseline_flow),1e-8)
        return minimize(lambda x:self.cost(x)/scale,baseline_flow,method='SLSQP',
                        bounds=[(.2/np.sqrt(10.),2.)]*len(baseline_flow),
                        constraints=[{'type':'ineq','fun':self.constraints}],
                        options={'maxiter':maxiter,'ftol':ftol})


def command_energy(policy,command,obs,start,target,oat_end,fan_eff,cop,kv,pump_eff,standing,ec,gc):
    g,supply,_=policy._physical(command,obs,start);flow=g/1206.;g=flow*1207.2
    coil,_=canonical_channels(policy,command,obs,start,target)
    a,d=command['continuous_action'],command['discrete_action'];fan=cooling=0.
    for j,(ctrl,inds) in enumerate(zip(policy.ahu_controllers,policy.groups)):
        if not d[ctrl['run_discrete_idx']]:continue
        pressure=max(200.,1000.*(float(a[ctrl['pressure_idx']])+1.))
        recirc=min(.7,(float(a[ctrl['recirc_idx']])+1.)/2.)
        setpoint=295.+10.*float(a[ctrl['temp_idx']])
        total=flow[inds].sum()
        fan+=total*pressure*(2.-recirc)/fan_eff[j]
        mixed=recirc*np.dot(flow[inds],target[inds])/total+(1.-recirc)*oat_end[j]
        cooling+=max(mixed-setpoint,0.)*1207.2*total/cop[j]
    wp=max(0.,10.*(float(a[policy.water_pressure_idx])+1.)) if d[policy.water_discrete_idx] else 0.
    valves=(a[policy.valve_indices].astype(float)+1.)/2.
    q=np.dot(kv,valves)*np.sqrt(wp)/3600.
    pump=q*wp*1e5/pump_eff
    energy=ec*(fan+cooling+pump)+gc*(coil.sum()+standing)
    return energy,flow,g,supply,coil,np.array([fan,cooling,pump,coil.sum(),standing])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    directory=parser.parse_args().directory;pr=read(directory/'protocol.json')
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    assert shutil.disk_usage(ROOT).free>=64*2**20
    assert not (directory/'report.json').exists()
    write(directory/'worker.json',{'pid':os.getpid(),'argv':Path('/proc/self/cmdline').read_bytes().decode().rstrip('\0').split('\0')})
    parent=read(ROOT/pr['parent_protocol']);ref=ROOT/parent['reference_profile'];rs=read(ref/'summary.json')
    _,meta,observations,_=episode(ref,parent['options'],8640)
    with np.load(ref/'trajectory.npz') as z:actions,discrete,rewards=z['actions'],z['discrete'],z['reward']
    config=ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env=load_hybrid_environment(config);env.metrics_path=None;env.reset(seed=42)
    p=AlignedBandPolicy(create_building_meta_data(env,config.parent),env.action_spec(),meta['config'],**parent['options'])
    sim=env.building.simulator;solver=sim._solver;hws=sim.hvac.hot_water_system
    assert hws.energy_balance and hws._header_resistance==0.
    order=[sim._coupled_vavs.index(z['vav_id']) for z in p.zones]
    sensed=solver._sensed[order]
    convection=sim._weather_controller.get_air_convection_coefficient(sim.current_timestamp)
    lu=splu(solver.matrix(convection),permc_spec='MMD_AT_PLUS_A')
    matrices=[]
    for source in [sensed.T.toarray(),solver._applied[:,order].toarray()]:
        matrices.append(np.asarray(sensed@np.hstack([lu.solve(source[:,j:j+8]) for j in range(0,len(order),8)])))
    bc,ba=matrices
    kv=np.array([sim.hvac.vavs[z['vav_id']]._reheat_max_water_flow_factor for z in p.zones])
    water_coeff=4180.*1000.*kv/3600.
    np.testing.assert_allclose(water_coeff,125.4,atol=1e-10)
    fan_eff=np.array([sim.hvac.vavs[c['zones'][0]['vav_id']].air_handler.fan_efficiency for c in p.ahu_controllers])
    cop=np.array([sim.hvac.vavs[c['zones'][0]['vav_id']].air_handler._cooling_cop for c in p.ahu_controllers])
    pump_eff=hws._pump._water_pump_efficiency
    weights=np.array([meta['weights'][k] for k in ['productivity_weight','energy_cost_weight','carbon_emission_weight']]);weights/=weights.sum()
    reward_meta=env.reward_function.json_metadata;em=env.reward_function._electricity_energy_cost;gm=env.reward_function._natural_gas_energy_cost
    rows=[];out=[];out_discrete=[]
    for step in parent['sample_steps']:
        folder=ROOT/parent['result_root']/f'step-{step}-gain-1';old_summary=read(folder/'summary.json')
        assert sha(folder/'trajectory.npz')==old_summary['trajectory_sha256']
        with np.load(folder/'trajectory.npz') as z:start,free,target=z['true_start_k'],z['no_hvac_end_k'],z['baseline_end_k']
        obs=np.asarray(observations[step],dtype=float);command={'continuous_action':actions[step].copy(),'discrete_action':discrete[step].copy()}
        tw=float(obs[p.tw_idx]);assert abs(tw-350.)<=1e-4
        oat=np.array([obs[c['oat_idx']] for c in p.ahu_controllers]);meter_oat=np.array([float(observations[step+1,c['oat_idx']]) for c in p.ahu_controllers])
        time=sim.current_timestamp+pd.Timedelta(step*sim.time_step_sec,unit='s');end=time+pd.Timedelta(sim.time_step_sec,unit='s')
        assert sim._weather_controller.get_air_convection_coefficient(time)==convection
        ep,gp=em.cost(time,end,1.),gm.cost(time,end,1.);eb,gb=em.carbon(time,end,1.),gm.carbon(time,end,1.)
        costmax=ep*reward_meta['max_electricity_rate']+gp*reward_meta['max_natural_gas_rate']
        carbonmax=eb*reward_meta['max_electricity_rate']+gb*reward_meta['max_natural_gas_rate']
        ec=weights[1]*ep/costmax+weights[2]*eb/carbonmax;gc=weights[1]*gp/costmax+weights[2]*gb/carbonmax
        standing=hws._heat_source.compute_thermal_dissipation_rate(tw,float(oat[0]))
        base,flow,g,supply,coil,powers=command_energy(p,command,obs,start,target,meter_oat,fan_eff,cop,kv,pump_eff,standing,ec,gc)
        measured_energy=float(rewards[step,2:]@weights[1:]);energy_error=abs(base-measured_energy)
        assert energy_error<=pr['maximum_energy_reconstruction_error'],(step,energy_error,base,measured_energy,powers)
        reconstructed=end_temperature(bc,ba,free,g,supply,coil);temperature_error=float(np.max(np.abs(reconstructed-target)))
        assert temperature_error<=pr['maximum_baseline_temperature_error_k'],(step,temperature_error)
        # Correct only bounded input/sensor rounding so baseline is exactly
        # feasible. Preserve and report the uncalibrated reconstruction above.
        calibrated_free=target-bc@coil-ba@(g*(supply-target))
        assert np.max(np.abs(calibrated_free-free))<=pr['maximum_free_rounding_adjustment_k']
        eligible=all(command['discrete_action'][c['run_discrete_idx']] for c in p.ahu_controllers)
        best_command={k:v.copy() for k,v in command.items()};best=base;success=False;message='Topology kept unchanged; no all-AHU-on allocation';iterations=0
        max_temperature_error=0.;accepted_temperature_error=0.;constraint_min=0.
        if eligible:
            recirc=np.array([min(.7,(float(command['continuous_action'][c['recirc_idx']])+1.)/2.) for c in p.ahu_controllers])
            setpoint=np.array([295.+10.*float(command['continuous_action'][c['temp_idx']]) for c in p.ahu_controllers])
            problem=AllocationProblem(bc,ba,calibrated_free,target,start,tw,oat,meter_oat,p.groups,recirc,setpoint,fan_eff,cop,water_coeff,kv,pump_eff,ec,gc,standing)
            initial_min=float(problem.constraints(flow).min());assert initial_min>=-1e-6,(step,initial_min)
            result=problem.optimize(flow,pr['maxiter'],pr['ftol']);success=bool(result.success);message=str(result.message);iterations=int(result.nit)
            proposed=result.x;constraint_min=float(problem.constraints(proposed).min())
            if constraint_min>=-pr['maximum_scaled_constraint_violation']:
                required=problem.required_coils(proposed);_,ts,pressures,_,_=problem.air(proposed)
                valve,water_pressure,_=problem.pump_reset(required,ts)
                candidate={k:v.copy() for k,v in command.items()};a=candidate['continuous_action']
                for j,(ctrl,inds) in enumerate(zip(p.ahu_controllers,p.groups)):
                    a[ctrl['pressure_idx']]=pressures[j]/1000.-1.
                    a[[z['damper_idx'] for z in ctrl['zones']]]=2.*proposed[inds]/(2.*np.sqrt(pressures[j]/2000.))-1.
                a[p.valve_indices]=2.*valve-1.;a[p.water_pressure_idx]=water_pressure/10.-1.
                candidate['discrete_action'][p.water_discrete_idx]=int(water_pressure>0.)
                if np.max(np.abs(a))<=1.+1e-6:
                    a[:]=np.clip(a,-1.,1.)
                    value,_,cg,cs,cc,_=command_energy(p,candidate,obs,start,target,meter_oat,fan_eff,cop,kv,pump_eff,standing,ec,gc)
                    predicted=end_temperature(bc,ba,calibrated_free,cg,cs,cc)
                    max_temperature_error=float(np.max(np.abs(predicted-target)))
                    if value<=base and max_temperature_error<=pr['maximum_quantized_temperature_error_k']:
                        best,best_command=value,candidate
                        accepted_temperature_error=max_temperature_error
        out.append(best_command['continuous_action'].copy())
        out_discrete.append(best_command['discrete_action'].copy())
        row={'step':step,'baseline_total_loss':float(-rewards[step,0]),'baseline_energy_loss':base,
             'candidate_energy_loss':best,'hypothetical_total_loss_same_comfort':float(-rewards[step,0]-base+best),
             'baseline_energy_reconstruction_error':energy_error,'baseline_max_temperature_error_k':temperature_error,
             'free_rounding_adjustment_max_k':float(np.max(np.abs(calibrated_free-free))),
             'all_AHU_on_eligible':bool(eligible),'optimizer_success':success,'optimizer_message':message,
             'optimizer_iterations':iterations,'constraint_min_scaled':constraint_min,
             'proposed_quantized_max_temperature_error_k':max_temperature_error,
             'accepted_quantized_max_temperature_error_k':accepted_temperature_error,
             'accepted_energy_improvement':bool(best<base),'reference_powers_fan_cooling_pump_coil_standing_w':powers.tolist()}
        rows.append(row);write(directory/'progress.json',{'rows':rows,'pid':os.getpid()});print({'step':step,'gain':(base-best)/max(base,1e-12),'success':success},flush=True)
    original=sum(r['baseline_total_loss'] for r in rows);candidate=sum(r['hypothetical_total_loss_same_comfort'] for r in rows)
    gain=1.-candidate/original;eligible=[r for r in rows if r['all_AHU_on_eligible']]
    convergence=sum(r['optimizer_success'] for r in eligible)/max(len(eligible),1)
    passed=gain>=pr['minimum_sampled_total_headroom'] and convergence>=pr['minimum_eligible_convergence_fraction'] and len(eligible)>=pr['minimum_eligible_samples']
    np.savez_compressed(directory/'candidate_commands.npz',actions=np.asarray(out),discrete=np.asarray(out_discrete),steps=np.asarray(parent['sample_steps']),bc=bc,ba=ba)
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    write(directory/'report.json',{'scope':__doc__,'rows':rows,'sampled_total_headroom_fraction':gain,
          'eligible_count':len(eligible),'eligible_optimizer_convergence_fraction':convergence,
          'passes_fixed_headroom_gate':bool(passed),'commands_sha256':sha(directory/'candidate_commands.npz'),
          'no_fresh_simulator_trajectory_or_actual_reward':True,'terminal_fabric_heat_not_equalized':True,
          'public_target_verified':False,'submission_exported':False})


if __name__=='__main__':main()
