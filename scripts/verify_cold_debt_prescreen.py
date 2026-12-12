#!/usr/bin/env python3
"""Recompute source-bound cold-debt prescreen and replay its causal commands."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from assess_predictive_trials import read,write,sha,episode,assert_reward_reconstruction
from smart_buildings.learning.cold_debt_preparation_policy import ColdDebtPreparationPolicy


def main():
    d=ROOT/'experiments/evidence/v43-cold-debt-preparation-20261211';pr=read(d/'protocol.json');r=read(d/'report.json')
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    assert sha(d/'trajectory.npz')==r['trajectory_sha256']
    joint_pr=read(ROOT/pr['joint_protocol']);old,meta,_,jr=episode(ROOT/pr['joint_reference'],joint_pr['options'],pr['steps'])
    assert meta['python']==sys.version
    assert all(importlib.metadata.version(k)==v for k,v in meta['packages'].items())
    earlier=read(ROOT/'experiments/evidence/v42-late-warm-storage-20261211/protocol.json')
    dependency='smart_buildings/learning/late_warm_storage_policy.py'
    assert sha(ROOT/dependency)==earlier['sources'][dependency]
    with np.load(ROOT/pr['v22_reference']/'trajectory.npz') as z:v22=z['reward'][:pr['steps']]
    with np.load(d/'trajectory.npz') as z:raw={k:z[k] for k in z.files}
    assert raw['observations'].shape==(pr['steps']+1,352) and raw['reward'].shape==(pr['steps'],4)
    assert np.isfinite(raw['observations']).all() and np.isfinite(raw['reward']).all()
    assert abs(raw['actions']).max()<=1. and np.isin(raw['discrete'],[0,1]).all()
    weights=np.asarray([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    assert_reward_reconstruction(raw['reward'],weights)
    score=float(-raw['reward'][:,0].mean());vscore=float(-v22[:,0].mean());gain=1.-score/old['score'];vgain=1.-score/vscore
    cd=float((raw['reward'][:,1].mean()-jr[:,1].mean())*weights[0])
    np.testing.assert_array_equal([score,old['score'],vscore,gain,vgain,cd],
        [r['candidate_shadow_loss'],r['actual_joint_reference_loss'],r['actual_v22_reference_loss'],r['relative_reduction_vs_joint'],r['relative_reduction_vs_v22'],r['absolute_comfort_increase_vs_joint']])
    p=ColdDebtPreparationPolicy(meta['meta'],None,meta['config'],**pr['options'])
    for t in range(pr['steps']):
        if t==pr['stop_new_early_ramps_step']:p.cold_debt_preparation=False
        a=p.get_action(raw['observations'][t])
        np.testing.assert_array_equal(a['continuous_action'],raw['actions'][t]);np.testing.assert_array_equal(a['discrete_action'],raw['discrete'][t])
    assert p.cold_debt_zone_calls==r['cold_debt_zone_calls'] and sorted(p.cold_debt_days)==r['cold_debt_days']
    gate=pr['gate'];checks={'gain_vs_joint':bool(gain>=gate['minimum_relative_reduction_vs_joint']),
         'gain_vs_v22':bool(vgain>=gate['minimum_relative_reduction_vs_v22']),'comfort_vs_joint':bool(cd<=gate['maximum_absolute_comfort_increase_vs_joint']),
         'coverage_zone_calls':bool(p.cold_debt_zone_calls>=gate['minimum_zone_calls']),
         'weekend_recovery_days':set(gate['required_recovery_days']).issubset(p.cold_debt_days)}
    assert checks==r['gate_components_passed'] and all(checks.values())==r['passes_shadow_prescreen']
    scope=read(d/'input_scope_verification.json');assert scope['all4608disabled_actions_exact_v32reference'] and scope['all4608enabled_actions_exact_under_both_unused_fills']
    phase=[]
    for name,start,end in [('firstweek',0,2016),('recovery7plus24h',2280,2592),('recovery14plus24h',4296,4608),('final24h',4320,4608)]:
        phase.append({'name':name,'start':start,'end':end,
             'candidate_loss':float(-raw['reward'][start:end,0].mean()),'joint_loss':float(-jr[start:end,0].mean()),
             'weighted_component_delta_vs_joint':((raw['reward'][start:end,1:]-jr[start:end,1:]).mean(0)*weights).tolist()})
    write(d/'independent_verification.json',{'verifier_sha256':sha(Path(__file__)),'sources_rawhash_commandbounds_float32reward_and_all_metrics_verified':True,
          'all4608commands_reproduced_from_own_current_recorded_sensors':True,'input_scope_checks_passed':True,
          'installed_packages_python_match_actual_reference':True,'imported_unused_storage_class_matches_earlier_frozen_v42_source':True,
          'gate_components_passed':checks,'original_prescreen_passed':bool(all(checks.values())),'phase_diagnostics':phase,
          'fixed_final24h_intervention_stop_does_not_qualify_always_enabled_official_controller':True,
          'no_public_gain_or_submission_claim':True})
    print({'verified':True,'gate_components':checks},flush=True)


if __name__=='__main__':main()
