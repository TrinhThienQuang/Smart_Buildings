"""Score end-of-command transition targets on the untouched official simulator."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import importlib.metadata
import random
import shutil
import sys
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha, episode, compare_inputs, assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data, validate_action
from smart_buildings.learning.meter_transition_policy import MeterTransitionPolicy

D = ROOT/'experiments/evidence/v47-meter-transition-20261211'


def main():
    pr = read(D/'protocol.json')
    parent = read(ROOT/pr['parent'])
    assert not (D/'report.json').exists() and shutil.disk_usage(ROOT).free >= 8*2**30
    manifest = read(D/'manifest.json')
    assert all(sha(ROOT/f)==h for f,h in manifest.items())
    joint = ROOT/'results/v32-joint-without-pressure-20261210'/('screen-'+pr['building']+'-'+pr['weather'])
    summary, meta, observations, baseline_rewards = episode(joint,parent['options'],pr['steps'])
    v22 = ROOT/parent['reference_roots']['v22']/('full-'+pr['building']+'-'+pr['weather'])
    v22_score,_ = compare_inputs(meta,observations,v22)
    assert meta['python']==sys.version and all(importlib.metadata.version(k)==v for k,v in meta['packages'].items())
    weights = np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    weights /= weights.sum()
    random.seed(parent['seed'])
    np.random.seed(parent['seed'])
    config = ROOT/'smart_buildings/training_scenarios'/pr['building']/pr['weather']/'config.gin'
    env = load_hybrid_environment(config)
    env.metrics_path = None
    p = MeterTransitionPolicy(create_building_meta_data(env,config.parent),env.action_spec(),meta['config'],**parent['options'])
    rooms = [z['vav_id'].replace('VAV_','room_') for z in p.zones]
    names = meta['meta']['observation_field_names']
    exogenous = [i for i,n in enumerate(names) if 'outside_air_temperature' in n or n.startswith(('dow_','hod_')) or n in ('comfort_mode_now','comfort_mode_soon','num_occupants')]
    rewards, actions, disc, events = [], [], [], []
    official = env.reward_function.compute_reward
    def capture(info):
        result = official(info)
        rewards.append([result.agent_reward_value,-result.normalized_productivity_regret,result.normalized_energy_cost,result.normalized_carbon_emission])
        if p.next_mode is not None and p.edge_zone_calls > old_calls:
            windows = np.array([[info.zone_reward_infos[r].heating_setpoint_temperature,
                                 info.zone_reward_infos[r].cooling_setpoint_temperature] for r in rooms])
            used = np.array([p.observed_windows[p.next_mode][z['vav_id']] for z in p.zones])
            events.append(dict(step=t,opening=p.next_mode,max_window_error_k=float(np.abs(windows-used).max())))
        return result
    env.reward_function.compute_reward = capture
    current,_ = env.reset(seed=parent['seed'])
    np.testing.assert_array_equal(current,observations[0])
    tape = [current.copy()]
    for t in range(pr['steps']):
        if t == pr['candidate_off_step']:
            p.anticipate_transition=False
        old_calls = p.edge_zone_calls
        a = p.get_action(current)
        assert np.isfinite(a['continuous_action']).all() and abs(a['continuous_action']).max()<=1 and np.isin(a['discrete_action'],[0,1]).all()
        current,r,term,trunc,_ = env.step(validate_action(a,env.action_spec()))
        assert not term and not trunc and r==rewards[-1][0]
        np.testing.assert_array_equal(current[exogenous],observations[t+1,exogenous])
        if not events:
            np.testing.assert_array_equal(current,observations[t+1])
            np.testing.assert_array_equal(rewards[-1],baseline_rewards[t])
        if events and events[-1]['step']==t:
            events[-1]['confirmed']=bool(current[p.comfort_now_idx]>.5)==events[-1]['opening']
        tape.append(current.copy())
        actions.append(a['continuous_action'])
        disc.append(a['discrete_action'])
        if (t+1)%288==0:
            write(D/'progress.json',dict(steps=t+1,pid=os.getpid(),events=len(events)))
            print(t+1, len(events), flush=True)
    rewards=np.stack(rewards)
    assert_reward_reconstruction(rewards,weights)
    score=float(-rewards[:,0].mean())
    delta=(rewards[:,1:].mean(0)-baseline_rewards[:,1:].mean(0))*weights
    ratios=[1-score/summary['score'],1-score/v22_score]
    correct = [sum(e['confirmed'] and e['max_window_error_k']<1e-4 and e['opening']==b for e in events) for b in (True,False)]
    false=len(events)-sum(correct)
    g=pr['gate']
    checks=dict(gain_joint=ratios[0]>=g['minimum_reduction_vs_joint'],gain_v22=ratios[1]>=g['minimum_reduction_vs_v22'],
        comfort=bool(delta[0]<=g['maximum_comfort_increase_vs_joint']),openings=correct[0]>=g['minimum_correct_openings'],
        closings=correct[1]>=g['minimum_correct_closings'],false_transitions=false<=g['maximum_false_transitions'])
    raw=D/'trajectory.npz'
    np.savez_compressed(raw,observations=tape,actions=actions,discrete=disc,reward=rewards)
    assert all(sha(ROOT/f)==h for f,h in manifest.items())
    write(D/'report.json',dict(candidate_score=score,joint_score=summary['score'],v22_score=v22_score,
        relative_gain_vs_joint=ratios[0],relative_gain_vs_v22=ratios[1],weighted_component_deltas=delta.tolist(),
        correct_openings_closings=correct,false_transitions=false,events=events,checks=checks,passes=all(checks.values()),
        trajectory_sha256=sha(raw),new_public_score=False))
    print(score,ratios,checks,flush=True)


if __name__=='__main__':
    main()
