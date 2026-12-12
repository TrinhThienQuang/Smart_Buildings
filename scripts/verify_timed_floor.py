"""Prove tape equivalence, or verify a completed V54 feedback trajectory."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import copy
import sys
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode,compare_inputs,assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from smart_buildings.learning.timed_vacant_floor_policy import TimedVacantFloorPolicy

D=ROOT/'experiments/evidence/v54-timed-vacant-floor-20261211'


def check(b,w,pr,parent,official):
    ref=ROOT/'results/v32-joint-without-pressure-20261210'/('screen-'+b+'-'+w)
    s,m,obs0,r0=episode(ref,parent['options'],pr['steps'])
    saved=D/(w+'.npz') if official else ref/'trajectory.npz'
    if official:
        report=read(D/(w+'.json'))
        assert sha(saved)==report['sha256']
    with np.load(saved,allow_pickle=False) as z:
        obs,rewards,aa,dd=[z[k] for k in ('observations','reward','actions','discrete')]
        depth=z['depth'] if official else None
    p=TimedVacantFloorPolicy(m['meta'],None,m['config'],**parent['options'])
    first=None
    different_days=set()
    last_deep=0.
    for t in range(len(aa)):
        # Only the snapshot comparison isolates this call from effects of
        # previous divergent commands in the observer and allocator history.
        day=t//288
        try_local=official and depth[t]>0 and day not in different_days
        shadow=copy.deepcopy(p) if try_local else None
        a=p.get_action(obs[t])
        if official:
            assert depth[t]==p.floor_reduction
        match=np.array_equal(a['continuous_action'],aa[t]) and np.array_equal(a['discrete_action'],dd[t])
        if not match:
            first=t
            if official:
                raise AssertionError((w,t,'controller replay differs'))
            break
        if try_local:
            shadow.timed_floor=False
            baseline=shadow.get_action(obs[t])
            if any(not np.array_equal(a[k],baseline[k]) for k in a):
                different_days.add(day)
        last_deep=max(last_deep,p.floor_reduction)
    result=dict(pair=[b,w],official=official,steps_checked=len(aa) if first is None else first+1,first_difference=first,
                all_actions_exact=first is None,maximum_extra_setback_k=last_deep,reference_hash=s['trajectory_sha256'])
    if official:
        v22,_=compare_inputs(m,obs,ROOT/parent['reference_roots']['v22']/('full-'+b+'-'+w))
        weights=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
        weights/=weights.sum()
        assert_reward_reconstruction(rewards,weights)
        score=-np.mean(rewards[:,0])
        gain=1-score/(-np.mean(r0[:,0]))
        deltas=(rewards[:,1:].mean(0)-r0[:,1:].mean(0))*weights
        np.testing.assert_allclose(deltas,report['component_deltas'],rtol=0,atol=1e-12)
        np.testing.assert_allclose([gain,1-score/v22],report['relative_reductions'],rtol=0,atol=1e-12)
        g=pr['gate']
        passes=bool(gain>=g['minimum_reduction_vs_joint_cold'] and 1-score/v22>=g['minimum_reduction_vs_v22_cold'] and deltas[0]<=g['maximum_weighted_comfort_delta_vs_joint'] and len(different_days)>=g['minimum_changed_nights'])
        result.update(score=float(score),same_internal_state_direct_change_days=sorted(different_days),passes_cold_gate=passes)
        if w==parent['pairs'][0][1]:
            assert passes==report['passes_cold_gate']
    return result


if __name__=='__main__':
    pr=read(D/'protocol.json')
    parent=read(ROOT/pr['parent'])
    assert all(sha(ROOT/k)==v for k,v in read(D/'manifest.json').items())
    if len(sys.argv)>1:
        b,w=parent['pairs'][int(sys.argv[1])]
        result=check(b,w,pr,parent,True)
        write(D/(w+'_verification.json'),result)
        print(result,flush=True)
    else:
        rows=[]
        for b,w in parent['pairs'][1:]:
            row=check(b,w,pr,parent,False)
            rows.append(row)
            print(row,flush=True)
        write(D/'remaining_pair_equivalence.json',dict(rows=rows))
