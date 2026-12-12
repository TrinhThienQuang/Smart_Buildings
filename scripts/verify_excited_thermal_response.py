#!/usr/bin/env python3
"""Read-only verification of completed excitation branches and model receipt."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse
import numpy as np
from assess_predictive_trials import read,write,sha,episode,assert_reward_reconstruction
from identify_excited_thermal_response import features,arx_response,stats
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    directory=parser.parse_args().directory
    protocol=read(directory/'protocol.json');assessment=read(directory/'assessment.json');completion=read(directory/'completion.json')
    assert completion['all_root_steps_and_baseline_branches_exact']
    assert all(sha(ROOT/p)==h for p,h in protocol['sources'].items())
    reference=ROOT/protocol['reference_profile'];rs=read(reference/'summary.json')
    _,meta,_,_=episode(reference,protocol['options'],8640)
    with np.load(reference/'trajectory.npz',allow_pickle=False) as z:
        ref={k:z[k] for k in ('observations','actions','discrete','reward')}
    assert rs['trajectory_sha256']==completion['reference_trajectory_sha256']
    policy=AlignedBandPolicy(meta['meta'],None,meta['config'],**protocol['options'])
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    names=meta['meta']['observation_field_names'];exog=[i for i,n in enumerate(names) if n.startswith(('hod_','dow_')) or n in ('num_occupants','comfort_mode_now','comfort_mode_soon') or 'outside_air_temperature' in n]
    exog=sorted(set(exog+[z[k] for z in policy.zones for k in ('lo_idx','hi_idx') if z[k] is not None]))
    horizon=protocol['horizon_steps'];steps=horizon+2
    records=[]
    origins=sorted(protocol['fit_origins']+protocol['test_origins'])
    replay=AlignedBandPolicy(meta['meta'],None,meta['config'],**protocol['options'])
    origin_parameters={}
    for t in range(max(origins)+1):
        command=replay.get_action(ref['observations'][t])
        np.testing.assert_array_equal(command['continuous_action'],ref['actions'][t])
        np.testing.assert_array_equal(command['discrete_action'],ref['discrete'][t])
        if t in origins:origin_parameters[t]=replay.theta.copy()
    for origin in sorted(protocol['fit_origins']+protocol['test_origins']):
        folder=ROOT/protocol['result_root']/f'origin-{origin}';sm=read(folder/'summary.json');branches={}
        assert sha(folder/'response.npz')==sm['response_sha256']
        with np.load(folder/'response.npz',allow_pickle=False) as z:response={k:z[k] for k in z.files}
        np.testing.assert_array_equal(response['origin_arx_theta'],origin_parameters[origin])
        random_scales=np.random.default_rng(protocol['excitation_seed']+origin).choice(protocol['valve_scales'],size=response['prbs_valve_scales'].shape)
        np.testing.assert_array_equal(random_scales,response['prbs_valve_scales'])
        for name in ('baseline','excited'):
            path=folder/f'{name}.npz';assert sha(path)==sm['branch_hashes'][name]
            with np.load(path,allow_pickle=False) as z:raw={k:z[k] for k in z.files}
            assert raw['observations'].shape[0]==steps+1 and raw['actions'].shape[0]==steps
            np.testing.assert_array_equal(raw['observations'][:,exog],ref['observations'][origin:origin+steps+1,exog])
            np.testing.assert_array_equal(raw['discrete'],ref['discrete'][origin:origin+steps])
            expected=ref['actions'][origin:origin+steps].copy()
            if name=='excited':
                for j in range(protocol['excitation_steps']):
                    valves=(expected[j,policy.valve_indices].astype(float)+1.)/2.
                    expected[j,policy.valve_indices]=2*valves*random_scales[j//protocol['hold_steps']]-1.
            np.testing.assert_array_equal(raw['actions'],expected)
            assert np.isfinite(raw['observations']).all() and np.isfinite(raw['actions']).all() and np.max(np.abs(raw['actions']))<=1.
            assert_reward_reconstruction(raw['reward'],weights)
            if name=='baseline':
                np.testing.assert_array_equal(raw['observations'],ref['observations'][origin:origin+steps+1])
                np.testing.assert_array_equal(raw['reward'],ref['reward'][origin:origin+steps])
            temp=raw['observations'][:,policy.t_indices]*policy._zone_std+policy._zone_mean
            heat=[]
            for j in range(horizon):
                g,supply,coil=policy._physical({'continuous_action':raw['actions'][j],'discrete_action':raw['discrete'][j]},raw['observations'][j],temp[j+1])
                heat.append((coil+g*(supply-temp[j+2]))/1000.)
            branches[name]=(np.asarray(heat),temp[2:horizon+2])
        q=branches['excited'][0]-branches['baseline'][0];y=branches['excited'][1]-branches['baseline'][1]
        np.testing.assert_array_equal(q,response['heat_kw_delta']);np.testing.assert_array_equal(y,response['sensor_temperature_delta_k'])
        records.append({'origin':origin,'x':features(q,protocol['time_constants_steps']),'y':y,'arx':arx_response(q,response['origin_arx_theta'])})
    assert sha(directory/'research_model.npz')==assessment['research_model_sha256']
    with np.load(directory/'research_model.npz',allow_pickle=False) as z:gains=z['gains_k_per_kw']
    assert np.isfinite(gains).all() and (gains>=0.).all()
    train=[r for r in records if r['origin'] in protocol['fit_origins']];test=[r for r in records if r['origin'] in protocol['test_origins']]
    x=np.concatenate([r['x'] for r in train]);y=np.concatenate([r['y'] for r in train]);maximum_kkt=0.
    for i,g in enumerate(gains):
        gradient=x[:,i].T@(x[:,i]@g-y[:,i])+protocol['ridge']*g
        violation=np.where(g>1e-8,np.abs(gradient),np.maximum(-gradient,0.))
        maximum_kkt=max(maximum_kkt,float(violation.max()))
    assert maximum_kkt<1e-7
    new=stats([np.einsum('tzm,zm->tz',r['x'],gains)-r['y'] for r in test]);old=stats([r['arx']-r['y'] for r in test])
    assert new==assessment['test_identified'] and old==assessment['test_frozen_origin_arx']
    assert 1.-new['rmse_k']/max(old['rmse_k'],1e-12)==assessment['test_rmse_reduction_vs_arx']
    gate=protocol['gate'];excited=[]
    for r,summary in zip(records,assessment['rows']):
        assert r['origin']==summary['origin']
        assert summary['identified']==stats([np.einsum('tzm,zm->tz',r['x'],gains)-r['y']])
        assert summary['frozen_origin_arx']==stats([r['arx']-r['y']])
        fraction=float(np.mean(np.max(np.abs(r['y']),axis=0)>=gate['minimum_peak_response_k']))
        assert fraction==summary['excited_room_fraction'];excited.append(fraction)
    passed=(new['rmse_k']<=gate['maximum_test_rmse_k'] and new['absolute_p95_k']<=gate['maximum_test_absolute_p95_k'] and new['worst_room_absolute_p95_k']<=gate['maximum_worst_room_p95_k'] and assessment['test_rmse_reduction_vs_arx']>=gate['minimum_rmse_reduction_vs_arx'] and min(excited)>=gate['minimum_excited_room_fraction'])
    assert passed==assessment['passes_conditional_response_gate']
    write(directory/'independent_verification.json',{'verifier_sha256':sha(Path(__file__)),'protocol_sha256':sha(directory/'protocol.json'),'all_branch_hashes_sources_reference_rewards_and_exogenous_verified':True,'all_baseline_branches_exact':True,'all4309reference_actions_and_origin_parameters_replayed_exactly':True,'only_declared_first12step_valves_changed':True,'mature_sensor_heat_and_response_reconstructed_exactly':True,'nnls_fit_only_training_origin_kkt_maximum_violation':maximum_kkt,'all_test_metrics_and_gate_exact':True,'passes_conditional_response_gate':bool(passed),'absolute_forecast_or_controller_qualification':False,'public_target_verified':False})
    print({'passes_conditional_response_gate':passed,'test_identified':new,'test_arx':old,'kkt':maximum_kkt})


if __name__=='__main__':main()
