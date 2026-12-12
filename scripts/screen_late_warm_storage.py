#!/usr/bin/env python3
"""Private matched-environment prescreen, not actual official rollout or score.

The tested controller receives only current participant sensors. Geometry,
baseline future state and per-room occupancy stay inside the environment.
Two final days disable new charging and account for thermal repayment.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import argparse
import importlib.metadata
import random
import shutil
import time
import numpy as np
from assess_predictive_trials import read,write,sha,episode
from validate_endogenous_difference_branch import load_raw
from matched_difference_environment import MatchedDifferenceEnvironment
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
from smart_buildings.learning.late_warm_storage_policy import LateWarmStoragePolicy


class PermutationStream:
    def __init__(self,building,solver):
        self.building=building;self.solver=solver;self.next=0
        self.flat=np.arange(building.temp.size,dtype=float).reshape(building.temp.shape)
        self.reverse=np.full(building.temp.size,-1,dtype=int);self.reverse[solver._solved]=np.arange(len(solver._solved))
    def __getitem__(self,t):
        assert t==self.next
        labels=self.flat.copy();self.building.convection_simulator.apply_convection(self.building.room_dict,labels)
        self.next+=1
        mapping=self.reverse[labels.ravel()[self.solver._solved].astype(int)]
        assert (mapping>=0).all();return mapping


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    d=parser.parse_args().directory;pr=read(d/'protocol.json')
    assert not (d/'report.json').exists()
    assert shutil.disk_usage(ROOT).free>=8*2**30
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    validation=ROOT/pr['long_validation'];assert sha(validation)==pr['long_validation_sha256'] and read(validation)['passes_long_branch_gate']
    parent=read(ROOT/pr['reference_protocol']);ref=ROOT/parent['reference_profile']
    _,meta,obs,reward=episode(ref,parent['options'],8640)
    assert meta['python']==sys.version and all(importlib.metadata.version(k)==v for k,v in meta['packages'].items())
    raw=load_raw(ref/'trajectory.npz');audit=ROOT/pr['occupancy_audit'];summary=read(audit/'summary.json')
    assert sha(audit/'diagnostics.npz')==summary['diagnostics_sha256']
    occupancy=load_raw(audit/'diagnostics.npz')['zone_occupancy']
    scope=read(ROOT/pr['observation_scope'])
    random.seed(42);np.random.seed(42)
    config=ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env=load_hybrid_environment(config);env.metrics_path=None;env.reset(seed=42)
    p=LateWarmStoragePolicy(create_building_meta_data(env,config.parent),env.action_spec(),meta['config'],**parent['options'])
    sim=env.building.simulator
    test=MatchedDifferenceEnvironment(env,p,raw,occupancy,PermutationStream(sim.building,sim._solver),scope['kept_indices'])
    current=test.reset(0);observations=[current.copy()];actions=[];discrete=[];rewards=[];temps=[];waters=[]
    started=time.monotonic()
    for t in range(pr['steps']):
        if t==pr['stop_new_charging_step']:p.late_storage=False
        action=p.get_action(current)
        current,result,end,water=test.step(action)
        observations.append(current.copy());actions.append(action['continuous_action']);discrete.append(action['discrete_action'])
        rewards.append(result);temps.append(end);waters.append(water)
        if (t+1)%288==0:
            write(d/'progress.json',{'pid':os.getpid(),'steps':t+1,'storage_zone_calls':p.late_storage_zone_calls,'elapsed_s':time.monotonic()-started})
            print({'steps':t+1,'storage_zone_calls':p.late_storage_zone_calls},flush=True)
    rewards=np.asarray(rewards);old=reward[:pr['steps']]
    weights=np.asarray([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    baseline=float(-old[:,0].mean());candidate=float(-rewards[:,0].mean());gain=1.-candidate/baseline
    comfort=float((rewards[:,1].mean()-old[:,1].mean())*weights[0])
    min_delta=float(test.field.room_delta().min());min_mass=float(test.field.mass.min())
    gate=pr['gate'];passed=bool(gain>=gate['minimum_relative_total_reduction'] and comfort<=gate['maximum_absolute_comfort_increase']
        and p.late_storage_zone_calls>=gate['minimum_zone_calls'] and len(p.late_storage_days)>=gate['minimum_days']
        and p.late_last_activation is not None and pr['steps']-p.late_last_activation>=288
        and min_delta>=-gate['maximum_terminal_cold_debt_k'] and min_mass>=-gate['maximum_terminal_cold_debt_k'])
    np.savez_compressed(d/'trajectory.npz',observations=observations,actions=actions,discrete=discrete,reward=rewards,true_end_k=temps,water_k=waters,
                        terminal_delta_air=test.field.air,terminal_delta_mass=test.field.mass)
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    write(d/'report.json',{'scope':__doc__,'baseline_shadow_reference_loss':baseline,'candidate_shadow_loss':candidate,'relative_total_reduction':gain,
          'absolute_comfort_increase':comfort,'storage_zone_calls':p.late_storage_zone_calls,'storage_days':sorted(p.late_storage_days),'last_storage_activation_step':p.late_last_activation,
          'minimum_terminal_room_delta_k':min_delta,'minimum_terminal_mass_delta_k':min_mass,'terminal_air_delta_rms_k':float(np.sqrt(np.mean(test.field.air**2))),
          'terminal_mass_delta_rms_k':float(np.sqrt(np.mean(test.field.mass**2))),'passes_shadow_prescreen':passed,'trajectory_sha256':sha(d/'trajectory.npz'),
          'unchanged_final_development_gate':True,'new_actual_simulator_reward_or_public_improvement':False,'elapsed_s':time.monotonic()-started})
    print({'passes_shadow_prescreen':passed,'relative_total_reduction':gain,'comfort_increase':comfort},flush=True)


if __name__=='__main__':main()
