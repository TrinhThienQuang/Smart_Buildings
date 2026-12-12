"""Replay the V47 causal policy and regrade the frozen cold test independently."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import sys
from pathlib import Path
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha, episode, compare_inputs, assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from smart_buildings.learning.meter_transition_policy import MeterTransitionPolicy

D=ROOT/'experiments/evidence/v47-meter-transition-20261211'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference-only',action='store_true')
    args=parser.parse_args()
    pr=read(D/'protocol.json')
    parent=read(ROOT/pr['parent'])
    pair=pr['building']+'-'+pr['weather']
    joint=ROOT/'results/v32-joint-without-pressure-20261210'/('screen-'+pair)
    baseline,meta,joint_obs,joint_rewards=episode(joint,parent['options'],pr['steps'])
    v22_score,_=compare_inputs(meta,joint_obs,ROOT/parent['reference_roots']['v22']/('full-'+pair))
    scope=read(ROOT/'experiments/evidence/v43-cold-debt-preparation-20261211/protocol.json')['observation_scope']
    keep=read(ROOT/scope)['kept_indices']
    unused=np.setdiff1d(np.arange(joint_obs.shape[1]),keep)
    def create(active):
        return MeterTransitionPolicy(meta['meta'],None,meta['config'],anticipate_transition=active,**parent['options'])
    data_path=joint/'trajectory.npz' if args.reference_only else D/'trajectory.npz'
    with np.load(data_path,allow_pickle=False) as file:
        obs, actions, discrete, rewards=(file[n] for n in ('observations','actions','discrete','reward'))
    p=create(not args.reference_only)
    altered=create(not args.reference_only)
    events=[]
    for t in range(pr['steps']):
        if t==pr['candidate_off_step']:
            p.anticipate_transition=altered.anticipate_transition=False
        prior=p.edge_zone_calls
        a=p.get_action(obs[t])
        np.testing.assert_array_equal(a['continuous_action'],actions[t])
        np.testing.assert_array_equal(a['discrete_action'],discrete[t])
        row=obs[t].copy()
        row[unused]=1234. if t%2 else -1234.
        alt=altered.get_action(row)
        for k in a:
            np.testing.assert_array_equal(a[k],alt[k])
        if p.edge_zone_calls>prior:
            events.append((t,p.next_mode))
    assert all(sha(ROOT/f)==h for f,h in read(D/'manifest.json').items())
    if args.reference_only:
        assert not events
        write(D/'reference_parity.json',dict(steps=pr['steps'],disabled_matches_joint=True,unused_fields=len(unused),
              verifier_sha256=sha(Path(__file__))))
        return
    report=read(D/'report.json')
    assert sha(data_path)==report['trajectory_sha256'] and events==[(e['step'],e['opening']) for e in report['events']]
    exog=[i for i,n in enumerate(meta['meta']['observation_field_names']) if n.startswith(('hod_','dow_')) or 'outside_air_temperature' in n or n in ('num_occupants','comfort_mode_now','comfort_mode_soon')]
    np.testing.assert_array_equal(obs[:,exog],joint_obs[:,exog])
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    weights/=weights.sum()
    assert_reward_reconstruction(rewards,weights)
    candidate=-rewards[:,0].mean()
    deltas=(rewards[:,1:]-joint_rewards[:,1:]).mean(0)*weights
    gains=[1-candidate/baseline['score'],1-candidate/v22_score]
    np.testing.assert_allclose(deltas,report['weighted_component_deltas'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(gains,[report['relative_gain_vs_joint'],report['relative_gain_vs_v22']],rtol=0,atol=1e-12)
    flags=obs[:,p.comfort_now_idx]>.5
    valid=[int(flags[t+1])==mode and flags[t]!=flags[t+1] and e['max_window_error_k']<1e-4
           for (t,mode),e in zip(events,report['events'])]
    opens=sum(int(ok and mode) for ok,(_,mode) in zip(valid,events))
    closes=sum(int(ok and not mode) for ok,(_,mode) in zip(valid,events))
    bad=len(events)-sum(valid)
    g=pr['gate']
    verdict=(gains[0]>=g['minimum_reduction_vs_joint'] and gains[1]>=g['minimum_reduction_vs_v22']
             and deltas[0]<=g['maximum_comfort_increase_vs_joint'] and opens>=g['minimum_correct_openings']
             and closes>=g['minimum_correct_closings'] and bad<=g['maximum_false_transitions'])
    assert bool(verdict)==report['passes']
    first=events[0][0] if events else pr['steps']
    np.testing.assert_array_equal(rewards[:first],joint_rewards[:first])
    daily=np.mean((joint_rewards[:,0]-rewards[:,0]).reshape(-1,288),axis=1)
    write(D/'verification.json',dict(steps=len(actions),own_action_replay_exact=True,alternating_unused_fills_exact=True,
          unused_fields=len(unused),valid_openings=opens,valid_closings=closes,false_events=int(bad),
          independently_reconstructed_gate=bool(verdict),first_intervention_step=first,
          daily_mean_loss_difference_vs_joint=daily.tolist(),verifier_sha256=sha(Path(__file__))))
    print(dict(score=candidate,gains=gains,verified=bool(verdict)),flush=True)


if __name__=='__main__':
    main()
