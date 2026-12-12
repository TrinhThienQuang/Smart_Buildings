#!/usr/bin/env python3
"""Causal two-source observer replay, not a simulator or reward rollout."""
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
from assess_predictive_trials import read,write,sha,episode
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
from smart_buildings.learning.two_source_thermal_observer import TwoSourceThermalObserver


def metrics(error,mask):
    values=error[mask]
    counts=mask.sum(0)
    per_room=[float(np.quantile(np.abs(error[mask[:,j],j]),.95))
              for j in range(error.shape[1]) if counts[j]>=20]
    return {'rmse_k':float(np.sqrt(np.mean(values**2))) if len(values) else 0.,
            'absolute_p95_k':float(np.quantile(np.abs(values),.95)) if len(values) else 0.,
            'worst_room_p95_k':max(per_room,default=0.),'samples':len(values),
            'rooms_with_at_least20_samples_fraction':float(np.mean(counts>=20))}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args();d=args.directory;pr=read(d/'protocol.json')
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    assert shutil.disk_usage(ROOT).free>=pr['minimum_free_report_bytes']
    assert not (d/'report.json').exists()
    reference=ROOT/pr['reference_profile'];rs=read(reference/'summary.json')
    _,meta,obs,_=episode(reference,rs['options'],8640)
    with np.load(reference/'trajectory.npz',allow_pickle=False) as z:actions,discrete=z['actions'],z['discrete']
    old=ThermalLoadPolicy(meta['meta'],None,meta['config'])
    new=TwoSourceThermalObserver(meta['meta'],None,meta['config'])
    disabled=TwoSourceThermalObserver(meta['meta'],None,meta['config'],two_sources=False)
    predictions={name:[] for name in ['old_now','old_end','new_now','new_end']}
    recovery=[];occupied=[];opening=None;previous_comfort=False
    for i in range(len(actions)-1):
        row=np.asarray(obs[i],dtype=float)
        temperature=row[old.t_indices]*old._zone_std+old._zone_mean
        command={'continuous_action':actions[i].copy(),'discrete_action':discrete[i].copy()}
        hour=float(np.arctan2(row[old.hod_sin_idx],row[old.hod_cos_idx])%(2*np.pi))*24/(2*np.pi)
        comfort=bool(row[old.comfort_now_idx]>.5)
        if comfort and not previous_comfort:opening=hour
        remaining=None if opening is None else (opening-hour)%24
        scheduled=(not comfort and remaining is not None and 1e-5<remaining<=2.+1e-5)
        active=np.zeros(len(old.zones),dtype=bool)
        for ctrl,inds in zip(old.ahu_controllers,old.groups):
            if command['discrete_action'][ctrl['run_discrete_idx']]:
                active[inds]=(command['continuous_action'][[z['reheat_idx'] for z in ctrl['zones']]]>-1.+1e-5)
        recovery.append(active&scheduled)
        count_index=old._name_to_idx.get('num_occupants')
        count=float(row[count_index]) if count_index is not None else 1.
        occupied.append(comfort and count>1e-8)
        forecasts={}
        for name,model in [('old',old),('new',new),('disabled',disabled)]:
            now,free=model._update(temperature)
            if name=='old':
                g,supply,coil=model._physical(command,row,now);b=model.theta[:,1]/1000.
                pred=(free+b*(coil+g*supply))/(1.+b*g)
            else:pred=model.predict_command(command,row,now,free)
            forecasts[name]=(now,free,pred)
            model.history.append(({k:v.copy() for k,v in command.items()},row.copy()))
        for a,b in zip(forecasts['old'],forecasts['disabled']):np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(old.theta,disabled.theta)
        # Future observations appear only here, AFTER prediction and updates.
        actual_now=np.asarray(obs[i+1,old.t_indices],dtype=float)*old._zone_std+old._zone_mean
        actual_end=np.asarray(obs[i+2,old.t_indices],dtype=float)*old._zone_std+old._zone_mean
        for name in ['old','new']:
            predictions[name+'_now'].append(forecasts[name][0]-actual_now)
            predictions[name+'_end'].append(forecasts[name][2]-actual_end)
        previous_comfort=comfort
    errors={k:np.asarray(v) for k,v in predictions.items()}
    mature=np.arange(len(actions)-1)>=pr['burnin_steps']
    masks={'all_after_burnin':np.repeat(mature[:,None],len(old.zones),axis=1),
           'occupied_after_burnin':np.repeat((mature&np.asarray(occupied))[:,None],len(old.zones),axis=1),
           'heating_recovery_after_burnin':np.asarray(recovery)&mature[:,None]}
    report={phase:{name:metrics(value,mask) for name,value in errors.items()} for phase,mask in masks.items()}
    cold=report['heating_recovery_after_burnin'];gate=pr['gate']
    gain=1.-cold['new_end']['rmse_k']/max(cold['old_end']['rmse_k'],1e-12)
    passed=(gain>=gate['minimum_recovery_end_rmse_reduction']
            and cold['new_end']['absolute_p95_k']<=gate['maximum_recovery_p95_k']
            and cold['new_end']['absolute_p95_k']<=cold['old_end']['absolute_p95_k']
            and cold['new_end']['worst_room_p95_k']<=gate['maximum_recovery_worst_room_p95_k']
            and cold['new_end']['samples']>=gate['minimum_recovery_samples']
            and cold['new_end']['rooms_with_at_least20_samples_fraction']>=gate['minimum_recovery_room_fraction']
            and all(report[phase]['new_'+target]['rmse_k']<=report[phase]['old_'+target]['rmse_k']*gate['maximum_other_rmse_ratio']
                    for phase in ['all_after_burnin','occupied_after_burnin'] for target in ['now','end']))
    np.savez_compressed(d/'prediction_errors.npz',**errors,**{name:mask for name,mask in masks.items()},
                        final_source_parameters=new.source_parameters)
    bc,ba=new.gains(new.source_parameters)
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    write(d/'report.json',{'scope':__doc__,'pair':[meta['building'],meta['weather']],
          'reference_trajectory_sha256':rs['trajectory_sha256'],'scored_predictions':len(actions)-1,
          'disabled_all8639_predictions_and_parameters_exact':True,'metrics':report,
          'recovery_end_rmse_reduction':gain,'passes_cold_observer_prescreen':bool(passed),
          'final_coil_air_gain_ratio_min_median_max':np.quantile(bc/ba,[0,.5,1.]).tolist(),
          'error_arrays_sha256':sha(d/'prediction_errors.npz'),
          'no_true_geometry_or_future_inputs_in_observer':True,'no_control_or_reward_gain_proven':True,
          'public_target_verified':False,'submission_exported':False})
    print({'gain':gain,'passes_cold_observer_prescreen':passed,'recovery_metrics':cold},flush=True)


if __name__=='__main__':main()
