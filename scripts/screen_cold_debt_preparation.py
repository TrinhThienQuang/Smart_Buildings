#!/usr/bin/env python3
"""Private cold-debt preparation prescreen with all old qualification gates.

Candidate current participant sensors drive feedback. Future baseline tape,
per-room occupancy labels and private geometry stay inside the test environment.
This is not an official new simulator rollout or a Public score.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import argparse
import random
import time
import shutil
import numpy as np
from assess_predictive_trials import read,write,sha,episode,compare_inputs
from validate_endogenous_difference_branch import load_raw
from matched_difference_environment import MatchedDifferenceEnvironment
from screen_late_warm_storage import PermutationStream
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
from smart_buildings.learning.cold_debt_preparation_policy import ColdDebtPreparationPolicy


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    d=parser.parse_args().directory;pr=read(d/'protocol.json')
    assert not (d/'report.json').exists()
    assert shutil.disk_usage(ROOT).free>=8*2**30
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    vp=ROOT/pr['long_validation'];assert sha(vp)==pr['long_validation_sha256'] and read(vp)['passes_long_branch_gate']
    parent=read(ROOT/pr['reference_protocol']);ref=ROOT/parent['reference_profile']
    _,meta,obs,_=episode(ref,parent['options'],8640);raw=load_raw(ref/'trajectory.npz')
    old_protocol=read(ROOT/pr['joint_protocol']);joint=ROOT/pr['joint_reference']
    joint_s,joint_m,joint_obs,joint_r=episode(joint,old_protocol['options'],pr['steps'])
    compare_inputs(joint_m,joint_obs,ref)
    v22=ROOT/pr['v22_reference'];v22_score,_=compare_inputs(joint_m,joint_obs,v22)
    audit=ROOT/pr['occupancy_audit'];sm=read(audit/'summary.json');assert sha(audit/'diagnostics.npz')==sm['diagnostics_sha256']
    occupancy=load_raw(audit/'diagnostics.npz')['zone_occupancy']
    scope=read(ROOT/pr['observation_scope'])
    random.seed(42);np.random.seed(42)
    config=ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env=load_hybrid_environment(config);env.metrics_path=None;env.reset(seed=42)
    p=ColdDebtPreparationPolicy(create_building_meta_data(env,config.parent),env.action_spec(),meta['config'],**pr['options'])
    sim=env.building.simulator;test=MatchedDifferenceEnvironment(env,p,raw,occupancy,PermutationStream(sim.building,sim._solver),scope['kept_indices'])
    current=test.reset(0);observations=[current.copy()];actions=[];discrete=[];rewards=[];temps=[];started=time.monotonic()
    for t in range(pr['steps']):
        if t==pr['stop_new_early_ramps_step']:p.cold_debt_preparation=False
        action=p.get_action(current);current,result,end,water=test.step(action)
        observations.append(current.copy());actions.append(action['continuous_action']);discrete.append(action['discrete_action']);rewards.append(result);temps.append(end)
        if (t+1)%288==0:
            write(d/'progress.json',{'pid':os.getpid(),'steps':t+1,'cold_debt_zone_calls':p.cold_debt_zone_calls,'cold_debt_days':sorted(p.cold_debt_days),'elapsed_s':time.monotonic()-started})
            print({'steps':t+1,'cold_debt_zone_calls':p.cold_debt_zone_calls},flush=True)
    rewards=np.asarray(rewards);score=float(-rewards[:,0].mean())
    weights=np.asarray([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    gain_joint=1.-score/joint_s['score'];gain_v22=1.-score/v22_score
    comfort_delta=float((rewards[:,1].mean()-joint_r[:,1].mean())*weights[0])
    gate=pr['gate'];checks={'gain_vs_joint':gain_joint>=gate['minimum_relative_reduction_vs_joint'],
       'gain_vs_v22':gain_v22>=gate['minimum_relative_reduction_vs_v22'],'comfort_vs_joint':comfort_delta<=gate['maximum_absolute_comfort_increase_vs_joint'],
       'coverage_zone_calls':p.cold_debt_zone_calls>=gate['minimum_zone_calls'],'weekend_recovery_days':set(gate['required_recovery_days']).issubset(p.cold_debt_days)}
    passed=bool(all(checks.values()))
    np.savez_compressed(d/'trajectory.npz',observations=observations,actions=actions,discrete=discrete,reward=rewards,true_end_k=temps,
                        terminal_delta_air=test.field.air,terminal_delta_mass=test.field.mass)
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    write(d/'report.json',{'scope':__doc__,'candidate_shadow_loss':score,'actual_joint_reference_loss':joint_s['score'],'actual_v22_reference_loss':v22_score,
         'relative_reduction_vs_joint':gain_joint,'relative_reduction_vs_v22':gain_v22,'absolute_comfort_increase_vs_joint':comfort_delta,
         'cold_debt_zone_calls':p.cold_debt_zone_calls,'cold_debt_days':sorted(p.cold_debt_days),'gate_components_passed':{k:bool(v) for k,v in checks.items()},
         'passes_shadow_prescreen':passed,'trajectory_sha256':sha(d/'trajectory.npz'),'final24h_new_early_ramps_disabled':True,
         'terminal_room_delta_vs_aligned_min_k':float(test.field.room_delta().min()),'terminal_mass_delta_vs_aligned_min_k':float(test.field.mass.min()),
         'old_joint_failed5percent_panel_and_final10percent_gates_unchanged':True,'new_actual_official_reward_or_public_score':False,'elapsed_s':time.monotonic()-started})
    print({'passed':passed,'gain_vs_joint':gain_joint,'gain_vs_v22':gain_v22,'comfort_delta_vs_joint':comfort_delta},flush=True)


if __name__=='__main__':main()
