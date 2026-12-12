#!/usr/bin/env python3
"""Correct two-channel spatial reconstruction; privileged diagnosis only.

Use the actual finite-volume geometry/material operator, known future net-heat
forcing, and regenerated future convection permutations. Those inputs are
unavailable to a submitted policy. No new controller, reward, or source edit.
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
import numpy as np
from scipy.sparse.linalg import splu
from assess_predictive_trials import read,write,sha,episode
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.smart_control.simulator import constants


def canonical_channels(policy,action,obs,start,end):
    g,supply,_=policy._physical(action,obs,start)
    # The legacy controller rounds rho*cp to1206; actual equipment uses1207.2.
    g=g*(constants.AIR_DENSITY*constants.AIR_HEAT_CAPACITY/1206.)
    a,d=action['continuous_action'],action['discrete_action']
    pressure=max(0.,10.*(float(a[policy.water_pressure_idx])+1.)) if d[policy.water_discrete_idx] else 0.
    valve=(a[policy.valve_indices].astype(float)+1.)/2.
    tw=float(obs[policy.tw_idx])
    coil=np.minimum(125.4*valve*np.sqrt(pressure)*np.maximum(tw-supply,0.),
                    g*np.maximum(min(tw,308.15)-supply,0.))
    return coil,g*(supply-end)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    directory=parser.parse_args().directory;protocol=read(directory/'protocol.json')
    assert all(sha(ROOT/p)==h for p,h in protocol['sources'].items())
    parent=read(ROOT/protocol['parent_protocol']);reference=ROOT/parent['reference_profile']
    _,meta,_,_=episode(reference,parent['options'],8640)
    random.seed(parent['seed']);np.random.seed(parent['seed'])
    config=ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env=load_hybrid_environment(config);env.metrics_path=None;env.reset(seed=parent['seed'])
    p=AlignedBandPolicy(create_building_meta_data(env,config.parent),env.action_spec(),meta['config'],**parent['options'])
    sim=env.building.simulator;solver=sim._solver;building=sim.building
    h=sim._weather_controller.get_air_convection_coefficient(sim.current_timestamp)
    lu=splu(solver.matrix(h),permc_spec='MMD_AT_PLUS_A')
    order=[sim._coupled_vavs.index(z['vav_id']) for z in p.zones]
    applied=solver._applied[:,order].toarray();sensed=solver._sensed[order]
    coil_applied=sensed.T.toarray()
    data={};horizon=parent['horizon_steps']
    for origin in sorted(parent['fit_origins']+parent['test_origins']):
        folder=ROOT/parent['result_root']/f'origin-{origin}';sm=read(folder/'summary.json');branches={}
        for name in ('baseline','excited'):
            file=folder/f'{name}.npz';assert sha(file)==sm['branch_hashes'][name]
            with np.load(file,allow_pickle=False) as z:raw={k:z[k] for k in z.files}
            obs=raw['observations'];temps=obs[:,p.t_indices]*p._zone_std+p._zone_mean;heat=[]
            for j in range(horizon):
                action={'continuous_action':raw['actions'][j],'discrete_action':raw['discrete'][j]}
                heat.append(canonical_channels(p,action,obs[j],temps[j+1],temps[j+2]))
            branches[name]={'q':np.asarray(heat),'temp':temps[2:horizon+2]}
        data[origin]={'channels':branches['excited']['q']-branches['baseline']['q'],
                      'response':branches['excited']['temp']-branches['baseline']['temp'],
                      'components':[]}
    flat=np.arange(building.temp.size,dtype=np.float64).reshape(building.temp.shape)
    reverse=np.full(building.temp.size,-1,dtype=int);reverse[solver._solved]=np.arange(len(solver._solved))
    active=None;air=mass=None
    for t in range(max(data)+horizon):
        if t in data:
            active=t;air=np.zeros_like(applied);mass=np.zeros_like(applied)
        # Convection draws depend on geometry/RNG alone. Regenerate exactly
        # the same swaps at the same absolute root steps using index labels.
        permutation=flat.copy()
        building.convection_simulator.apply_convection(building.room_dict,permutation)
        if active is None:continue
        j=t-active
        forcing=solver._capacitance_rate[:,None]*air+solver._mass_coupling[:,None]*mass
        forcing+=coil_applied*data[active]['channels'][j,0][None,:]
        forcing+=applied*data[active]['channels'][j,1][None,:]
        air=np.hstack([lu.solve(forcing[:,k:k+8]) for k in range(0,len(p.zones),8)])
        mass=solver._mass_retained[:,None]*mass+solver._mass_gained[:,None]*air
        mapping=reverse[permutation.ravel()[solver._solved].astype(int)]
        assert (mapping>=0).all()
        air=air[mapping]
        data[active]['components'].append(sensed@air)
        if j==horizon-1:
            print({'origin':active,'finished_spatial_response':True},flush=True);active=None
    rows=[];errors=[]
    for origin,r in data.items():
        components=np.asarray(r['components']);full=components.sum(2);own=np.diagonal(components,axis1=1,axis2=2)
        actual=r['response'];error=full-actual;errors.append(error)
        cross=full-own
        rows.append({'origin':origin,'full_geometry_rmse_k':float(np.sqrt(np.mean(error**2))),
                     'diagonal_only_rmse_k':float(np.sqrt(np.mean((own-actual)**2))),
                     'maximum_abs_full_geometry_error_k':float(np.max(np.abs(error))),
                     'cross_room_contribution_rms_k':float(np.sqrt(np.mean(cross**2))),
                     'room9_peak_full_own_cross_actual_k':[float(np.max(np.abs(v[:,8]))) for v in [full,own,cross,actual]]})
        np.savez_compressed(directory/f'origin-{origin}.npz',response_by_source_room_k=components,
                            actual_sensor_response_k=actual,canonical_coil_and_air_delta_w=r['channels'])
    error=np.concatenate(errors);rmse=float(np.sqrt(np.mean(error**2)))
    assert all(sha(ROOT/p)==h for p,h in protocol['sources'].items())
    write(directory/'report.json',{'scope':__doc__,'rows':rows,'pooled_geometry_rmse_k':rmse,
         'pooled_maximum_abs_error_k':float(np.max(np.abs(error))),
         'satisfies_predeclared_geometry_reconstruction_tolerance':rmse<=protocol['maximum_reconstruction_rmse_k'],
         'room_order':[z['vav_id'] for z in p.zones],
         'result_hashes':{f'origin-{o}.npz':sha(directory/f'origin-{o}.npz') for o in data},
         'two_source_maps_used':True,'coil_uniform_map_equals_sensing_transpose':True,
         'no_model_fit_or_gate_change':True,'geometry_future_forcing_and_future_shuffle_are_privileged':True,
         'deployable_forecast_or_score_improvement_proven':False,'public_target_verified':False})
    print({'pooled_geometry_rmse_k':rmse},flush=True)


if __name__=='__main__':main()
