#!/usr/bin/env python3
"""Inspect known per-zone target offsets in unchanged recorded preparation.

No new controller, reward rollout or future label is used. Observed comfort
windows come only from previous participant observations.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import argparse
import numpy as np
from assess_predictive_trials import read,write,sha,episode
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    d=parser.parse_args().directory;pr=read(d/'protocol.json')
    assert all(sha(ROOT/f)==h for f,h in pr['sources'].items())
    assert not (d/'report.json').exists()
    parent=read(ROOT/pr['reference_protocol']);ref=ROOT/parent['reference_profile']
    _,meta,obs,_=episode(ref,parent['options'],8640)
    with np.load(ref/'trajectory.npz') as z:actions,discrete=z['actions'],z['discrete']
    p=AlignedBandPolicy(meta['meta'],None,meta['config'],**parent['options'])
    lower=np.full(len(p.zones),np.nan);rows=[];capture=p._allocate
    def allocate(ctrl,inds,now,free,lo,hi,tw,oat):
        lower[inds]=lo
        return capture(ctrl,inds,now,free,lo,hi,tw,oat)
    p._allocate=allocate
    for t in range(len(actions)):
        action=p.get_action(obs[t])
        np.testing.assert_array_equal(action['continuous_action'],actions[t]);np.testing.assert_array_equal(action['discrete_action'],discrete[t])
        if p.preparing and obs[t,p.comfort_soon_idx]>.5 and obs[t,p.comfort_now_idx]<.5 and not p.observed_vacant:
            for i,z in enumerate(p.zones):
                known=p.observed_windows[True].get(z['vav_id'])
                if known is None:continue
                desired=float(known[0])+p.comfort_margin
                rows.append((t,i,float(lower[i]),desired,desired-lower[i]))
    data=np.asarray(rows);significant=np.abs(data[:,4])>=pr['minimum_abs_difference_k']
    rooms=np.unique(data[significant,1]).astype(int)
    np.savez_compressed(d/'target_comparisons.npz',rows=data)
    write(d/'report.json',{'scope':__doc__,'all8640_reference_actions_exact':True,'known_preparation_room_calls':len(data),
          'significant_room_calls':int(significant.sum()),'significant_rooms':rooms.tolist(),
          'target_difference_min_median_max_k':np.quantile(data[:,4],[0,.5,1]).tolist(),
          'current_lower_min_median_max_k':np.quantile(data[:,2],[0,.5,1]).tolist(),
          'observed_occupied_target_min_median_max_k':np.quantile(data[:,3],[0,.5,1]).tolist(),
          'passes_mechanism_coverage':bool(significant.sum()>=pr['minimum_room_calls'] and len(rooms)>=pr['minimum_rooms']),
          'comparisons_sha256':sha(d/'target_comparisons.npz'),'not_a_reward_gain_or_optimality_claim':True})
    print({'significant_room_calls':int(significant.sum()),'significant_rooms':len(rooms),'difference_range':np.quantile(data[:,4],[0,.5,1]).tolist()},flush=True)


if __name__=='__main__':main()
