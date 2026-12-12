#!/usr/bin/env python3
"""Full existing-reference action parity after masking unused observations.

Finite values are required by the original controller's observation guard.
This does not qualify a new controller or a new counterfactual observation API.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse
import numpy as np
from assess_predictive_trials import read,write,sha,episode
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    d=parser.parse_args().directory;pr=read(d/'protocol.json')
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    assert not (d/'report.json').exists()
    parent=read(ROOT/pr['parent_protocol']);reference=ROOT/parent['reference_profile']
    _,meta,obs,_=episode(reference,parent['options'],8640)
    with np.load(reference/'trajectory.npz') as z: actions,discrete=z['actions'],z['discrete']
    policies=[AlignedBandPolicy(meta['meta'],None,meta['config'],**parent['options']) for _ in range(3)]
    p=policies[0]
    keep=set(p.t_indices.tolist()+[p.tw_idx,p.occupancy_index,p.hod_sin_idx,p.hod_cos_idx,p.dow_sin_idx,p.dow_cos_idx,p.comfort_now_idx,p.comfort_soon_idx])
    keep.update(c['oat_idx'] for c in p.ahu_controllers)
    keep.update(z[k] for z in p.zones for k in ('lo_idx','hi_idx'))
    keep.discard(None);keep=sorted(keep)
    unused=np.asarray([j for j in range(obs.shape[1]) if j not in keep])
    for t in range(len(actions)):
        for k,policy in enumerate(policies):
            row=obs[t].copy()
            if k: row[unused]=pr['unused_values'][k-1]
            command=policy.get_action(row)
            np.testing.assert_array_equal(command['continuous_action'],actions[t],err_msg=f'continuous step{t}variant{k}')
            np.testing.assert_array_equal(command['discrete_action'],discrete[t],err_msg=f'discrete step{t}variant{k}')
        if (t+1)%288==0:write(d/'progress.json',{'pid':os.getpid(),'verified_steps':t+1})
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    write(d/'report.json',{'all8640_reference_actions_exact':True,'all8640_actions_exact_for_both_unused_finite_fills':True,
          'finite_fills':pr['unused_values'],'observation_columns':obs.shape[1],'kept_indices':keep,'kept_field_names':[meta['meta']['observation_field_names'][i] for i in keep],
          'unused_count':len(unused),'scope':'Frozen AlignedBandPolicy MRO on this recorded known reference only; new policy/input code requires its own audit. No future or privileged labels supplied to a controller.',
          'new_counterfactual_full_observation_api_or_score_qualified':False})
    print({'steps':len(actions),'kept':len(keep),'unused':len(unused),'exact':True},flush=True)


if __name__=='__main__':main()
