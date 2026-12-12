#!/usr/bin/env python3
"""24h private test-environment validation against untouched official simulator.

No candidate competition controller or Public score is produced. Candidate
labels are used only to assess generated states/rewards; participant controllers
receive current observations and their own actual command history only.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse
import copy
import importlib.metadata
import random
import shutil
import time
import numpy as np
from assess_predictive_trials import read,write,sha,episode,assert_reward_reconstruction
from oracle_branch_runtime import clone_environment,capture_rng,restore_rng
from validate_endogenous_difference_branch import command,load_raw
from validate_difference_branch_reward import reward_vector
from matched_difference_environment import MatchedDifferenceEnvironment,valve_excitation
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data,validate_action
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


def summary_errors(predicted,actual):
    error=np.asarray(predicted)-np.asarray(actual)
    return {'rmse':float(np.sqrt(np.mean(error**2))),'max_abs':float(np.abs(error).max())}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    d=parser.parse_args().directory;pr=read(d/'protocol.json');started=time.monotonic()
    resume=read(d/'resume_manifest.json')
    assert sha(Path(__file__))==resume['resume_source_sha256']
    assert all(sha(ROOT/f)==h for f,h in resume['preserved_hashes'].items())
    assert not (d/'report.json').exists()
    assert shutil.disk_usage(ROOT).free>=8*2**30
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    parent=read(ROOT/pr['reference_protocol']);ref=ROOT/parent['reference_profile']
    _,meta,expected_obs,expected_reward=episode(ref,parent['options'],8640)
    assert meta['python']==sys.version
    assert all(importlib.metadata.version(k)==v for k,v in meta['packages'].items())
    reference=load_raw(ref/'trajectory.npz')
    audit=ROOT/pr['occupancy_audit'];asm=read(audit/'summary.json');am=read(audit/'metadata.json')
    assert sha(audit/'diagnostics.npz')==asm['diagnostics_sha256']
    assert sha(audit/'metadata.json')==asm['metadata_sha256']
    assert all(sha(ROOT/f)==h for f,h in am['sources'].items())
    occupancy=load_raw(audit/'diagnostics.npz')['zone_occupancy']
    scope=read(ROOT/pr['observation_scope']);assert sha(ROOT/pr['observation_scope'])==pr['observation_scope_sha256']
    random.seed(42);np.random.seed(42)
    config=ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env=load_hybrid_environment(config);env.metrics_path=None;obs,_=env.reset(seed=42)
    metadata=create_building_meta_data(env,config.parent)
    policy=AlignedBandPolicy(metadata,env.action_spec(),meta['config'],**parent['options'])
    rooms=[z['vav_id'].replace('VAV_','room_') for z in policy.zones];assert rooms==am['zone_order']
    keep=scope['kept_indices'];exogenous=[i for i in keep if i not in set(policy.t_indices.tolist()+[policy.tw_idx])]
    weights=np.asarray([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    root_rng=capture_rng();shadow_base=clone_environment(env)
    sim=shadow_base.building.simulator;s=sim._solver;building=sim.building
    flat=np.arange(building.temp.size,dtype=float).reshape(building.temp.shape)
    reverse=np.full(building.temp.size,-1,dtype=int);reverse[s._solved]=np.arange(len(s._solved))
    required=set(t for origin in pr['origins'] for t in range(origin,origin+pr['horizon_steps']))
    mappings={}
    for t in range(max(required)+1):
        labels=flat.copy();building.convection_simulator.apply_convection(building.room_dict,labels)
        if t in required:
            mapping=reverse[labels.ravel()[s._solved].astype(int)]
            assert (mapping>=0).all();mappings[t]=mapping.astype(np.int32)
    shadow=MatchedDifferenceEnvironment(shadow_base,policy,reference,occupancy,mappings,keep)
    restore_rng(root_rng)
    rows=[read(d/f'origin-{o}/summary.json') for o in resume['completed_origins']]
    for step in range(max(pr['origins'])+1):
        np.testing.assert_array_equal(obs,expected_obs[step])
        if step in pr['origins'] and step not in resume['completed_origins']:
            assert shutil.disk_usage(ROOT).free>=8*2**30
            folder=d/f'origin-{step}';folder.mkdir(exist_ok=True)
            before_rng=capture_rng();origin_policy=copy.deepcopy(policy)
            branch_results={}
            scales=np.random.default_rng(pr['excitation_seed']+step).choice(pr['valve_scales'],size=(pr['excitation_steps']//pr['hold_steps'],len(policy.zones)))
            for name in ('baseline','excited_feedback'):
                if name in resume['reusable_branches'].get(str(step),[]):
                    branch_results[name]=load_raw(folder/f'{name}.npz')
                    continue
                assert not (folder/f'{name}.npz').exists()
                restore_rng(before_rng);clone=clone_environment(env);bp=copy.deepcopy(origin_policy);bo=obs.copy()
                observations=[bo.copy()];actions=[];discrete=[];rewards=[];true_end=[];waters=[];occupancy_rows=[]
                reward_original=clone.reward_function.compute_reward
                def capture(info):
                    index=step+len(rewards)
                    counts=np.asarray([info.zone_reward_infos[room].average_occupancy for room in rooms])
                    np.testing.assert_array_equal(counts,occupancy[index])
                    occupancy_rows.append(counts)
                    result=reward_original(info);rewards.append(reward_vector(result));return result
                clone.reward_function.compute_reward=capture
                for j in range(pr['horizon_steps']):
                    a=bp.get_action(bo)
                    if name=='excited_feedback' and j<pr['excitation_steps']:
                        a=valve_excitation(bp,bo,a,scales[j//pr['hold_steps']])
                    bo,rew,terminal,truncated,_=clone.step(validate_action(a,clone.action_spec()))
                    assert not terminal and not truncated
                    np.testing.assert_array_equal(bo[exogenous],expected_obs[step+j+1,exogenous])
                    if name=='baseline':
                        np.testing.assert_array_equal(a['continuous_action'],reference['actions'][step+j])
                        np.testing.assert_array_equal(a['discrete_action'],reference['discrete'][step+j])
                        np.testing.assert_array_equal(bo,expected_obs[step+j+1])
                        np.testing.assert_array_equal(rewards[-1],expected_reward[step+j])
                    actual=clone.building.simulator.building.get_zone_average_temps()
                    true_end.append([actual[room] for room in rooms]);waters.append(float(bo[policy.tw_idx]))
                    observations.append(bo.copy());actions.append(a['continuous_action'].copy());discrete.append(a['discrete_action'].copy())
                    if (j+1)%72==0:
                        write(d/'resume_progress.json',{'pid':os.getpid(),'root_step':step,'branch':name,'branch_steps':j+1,'completed_origins':len(rows),'elapsed_s':time.monotonic()-started})
                branch_sim=clone.building.simulator
                result={'observations':np.asarray(observations),'actions':np.asarray(actions),'discrete':np.asarray(discrete),'reward':np.asarray(rewards),
                        'true_end_k':np.asarray(true_end),'water_k':np.asarray(waters),'occupancy':np.asarray(occupancy_rows),
                        'terminal_air':branch_sim.building.temp.ravel()[branch_sim._solver._solved].copy(),
                        'terminal_mass':branch_sim._solver._mass_temp.copy()}
                assert_reward_reconstruction(result['reward'],weights)
                np.savez_compressed(folder/f'{name}.npz',**result);branch_results[name]=result
                del clone,bp
                print({'origin':step,'branch':name,'actual24h_complete':True},flush=True)
            restore_rng(before_rng)
            # Fixed command replay: no candidate physical sensor input.
            target=branch_results['excited_feedback'];baseline=branch_results['baseline']
            so=shadow.reset(step);fixed={'observations':[so.copy()],'end':[],'water':[],'reward':[]}
            for j in range(pr['horizon_steps']):
                so,sr,se,sw=shadow.step(command(target,j))
                fixed['observations'].append(so.copy());fixed['end'].append(se);fixed['water'].append(sw);fixed['reward'].append(sr)
            fixed={k:np.asarray(v) for k,v in fixed.items()}
            fixed_air_error=shadow.field.air-(target['terminal_air']-baseline['terminal_air'])
            fixed_mass_error=shadow.field.mass-(target['terminal_mass']-baseline['terminal_mass'])
            # Fully endogenous feedback: its policy reads only its own projected
            # participant observations. Actual future commands are not reused.
            so=shadow.reset(step);sp=copy.deepcopy(origin_policy)
            feedback={'observations':[so.copy()],'actions':[],'discrete':[],'end':[],'water':[],'reward':[]}
            for j in range(pr['horizon_steps']):
                a=sp.get_action(so)
                if j<pr['excitation_steps']: a=valve_excitation(sp,so,a,scales[j//pr['hold_steps']])
                so,sr,se,sw=shadow.step(a)
                feedback['observations'].append(so.copy());feedback['actions'].append(a['continuous_action']);feedback['discrete'].append(a['discrete_action'])
                feedback['end'].append(se);feedback['water'].append(sw);feedback['reward'].append(sr)
            feedback={k:np.asarray(v) for k,v in feedback.items()}
            row={'origin':step,'hours':24,'baseline_observations_commands_reward_all_exact':True,'occupancy_labels_actual_branch_exact':True,
                 'fixed_temperature':summary_errors(fixed['end'],target['true_end_k']),'fixed_water':summary_errors(fixed['water'],target['water_k']),
                 'fixed_reward':summary_errors(fixed['reward'],target['reward']),'fixed_total_reward_rmse':float(np.sqrt(np.mean((fixed['reward'][:,0]-target['reward'][:,0])**2))),
                 'fixed_terminal_air':summary_errors(fixed_air_error,0.),'fixed_terminal_mass':summary_errors(fixed_mass_error,0.),
                 'feedback_temperature':summary_errors(feedback['end'],target['true_end_k']),'feedback_water':summary_errors(feedback['water'],target['water_k']),
                 'feedback_mean_loss_abs_error':float(abs(feedback['reward'][:,0].mean()-target['reward'][:,0].mean())),
                 'feedback_max_action_error':float(np.max(np.abs(feedback['actions']-target['actions']))),
                 'feedback_discrete_mismatch_commands':int(np.any(feedback['discrete']!=target['discrete'],axis=1).sum()),
                 'actual_branch_mean_loss':float(-target['reward'][:,0].mean()),'shadow_feedback_mean_loss':float(-feedback['reward'][:,0].mean())}
            gate=pr['gate']
            row['passes_fixed_gate']=bool(row['fixed_temperature']['rmse']<=gate['fixed_temperature_rmse_k'] and row['fixed_temperature']['max_abs']<=gate['fixed_temperature_max_k']
                and row['fixed_water']['max_abs']<=gate['water_max_k'] and row['fixed_reward']['max_abs']<=gate['fixed_reward_component_max']
                and row['fixed_total_reward_rmse']<=gate['fixed_total_reward_rmse'] and row['fixed_terminal_air']['max_abs']<=gate['terminal_field_max_k'] and row['fixed_terminal_mass']['max_abs']<=gate['terminal_field_max_k'])
            row['passes_feedback_gate']=bool(row['feedback_temperature']['rmse']<=gate['feedback_temperature_rmse_k'] and row['feedback_temperature']['max_abs']<=gate['feedback_temperature_max_k']
                and row['feedback_water']['max_abs']<=gate['water_max_k'] and row['feedback_mean_loss_abs_error']<=gate['feedback_mean_loss_abs_error'])
            np.savez_compressed(folder/'shadow.npz',**{f'fixed_{k}':v for k,v in fixed.items()},**{f'feedback_{k}':v for k,v in feedback.items()},
                                fixed_terminal_air_error=fixed_air_error,fixed_terminal_mass_error=fixed_mass_error)
            row['result_hashes']={name:sha(folder/f'{name}.npz') for name in ('baseline','excited_feedback','shadow')}
            write(folder/'summary.json',row);rows.append(row);write(d/'partial_report.json',{'rows':rows})
            print(row,flush=True);restore_rng(before_rng)
        action=policy.get_action(obs)
        np.testing.assert_array_equal(action['continuous_action'],reference['actions'][step]);np.testing.assert_array_equal(action['discrete_action'],reference['discrete'][step])
        obs,reward,terminal,truncated,_=env.step(validate_action(action,env.action_spec()))
        assert reward==expected_reward[step,0] and not terminal and not truncated
        if (step+1)%72==0:
            write(d/'resume_progress.json',{'pid':os.getpid(),'root_step':step+1,'branch':'root','completed_origins':len(rows),'elapsed_s':time.monotonic()-started})
    assert all(sha(ROOT/f)==h for f,h in resume['preserved_hashes'].items())
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    write(d/'report.json',{'scope':__doc__,'rows':rows,'all_baseline_and_root_parity_exact':True,'all_occupancy_labels_actual_branch_exact':True,
          'passes_long_branch_gate':all(r['passes_fixed_gate'] and r['passes_feedback_gate'] for r in rows),'elapsed_s':time.monotonic()-started,
          'official_actual_branch_steps':len(rows)*2*pr['horizon_steps'],'official_root_steps':max(pr['origins'])+1,
          'only_current_participant_inputs_for_both_feedback_policies':True,'new_policy_reward_gain_or_public_score':False})
    print({'complete':True,'passes':all(r['passes_fixed_gate'] and r['passes_feedback_gate'] for r in rows)},flush=True)


if __name__=='__main__':main()
