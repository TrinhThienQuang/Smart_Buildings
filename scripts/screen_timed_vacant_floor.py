"""Official feedback screen; the old V32 comparisons stay frozen."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import random
import sys
import shutil
import importlib.metadata
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode,compare_inputs,assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data,validate_action
from smart_buildings.learning.timed_vacant_floor_policy import TimedVacantFloorPolicy

D=ROOT/'experiments/evidence/v54-timed-vacant-floor-20261211'


def main():
    pr=read(D/'protocol.json')
    parent=read(ROOT/pr['parent'])
    b,w=parent['pairs'][int(sys.argv[1])]
    if int(sys.argv[1])>0:
        assert read(D/(parent['pairs'][0][1]+'.json'))['passes_cold_gate']
    assert not (D/(w+'.json')).exists() and shutil.disk_usage(ROOT).free>=8*2**30
    manifest=read(D/'manifest.json')
    assert all(sha(ROOT/k)==v for k,v in manifest.items())
    joint=ROOT/'results/v32-joint-without-pressure-20261210'/('screen-'+b+'-'+w)
    ref=ROOT/parent['reference_roots']['v22']/('full-'+b+'-'+w)
    summary,meta,expected,base=episode(joint,parent['options'],pr['steps'])
    v22,_=compare_inputs(meta,expected,ref)
    assert meta['python']==sys.version and all(importlib.metadata.version(k)==v for k,v in meta['packages'].items())
    with np.load(joint/'trajectory.npz') as raw:
        old_a,old_d=raw['actions'],raw['discrete']
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    weights/=weights.sum()
    random.seed(parent['seed'])
    np.random.seed(parent['seed'])
    config=ROOT/'smart_buildings/training_scenarios'/b/w/'config.gin'
    env=load_hybrid_environment(config)
    env.metrics_path=None
    p=TimedVacantFloorPolicy(create_building_meta_data(env,config.parent),env.action_spec(),meta['config'],**parent['options'])
    current,_=env.reset(seed=parent['seed'])
    np.testing.assert_array_equal(current,expected[0])
    rewards,states,actions,switches,depth=[],[current.copy()],[],[],[]
    fn=env.reward_function.compute_reward
    def capture(info):
        v=fn(info)
        rewards.append([v.agent_reward_value,-v.normalized_productivity_regret,v.normalized_energy_cost,v.normalized_carbon_emission])
        return v
    env.reward_function.compute_reward=capture
    names=meta['meta']['observation_field_names']
    ex=[i for i,k in enumerate(names) if k.startswith(('hod_','dow_')) or k in ('comfort_mode_now','comfort_mode_soon','num_occupants') or 'outside_air_temperature' in k]
    first=None
    for t in range(pr['steps']):
        a=p.get_action(current)
        if p.floor_reduction>0:
            assert current[p.comfort_now_idx]<=.5 and current[p.comfort_soon_idx]<=.5 and abs(float(current[p.occupancy_index])*p.occupancy_std+p.occupancy_mean)<1e-8 and not p.preparing
        if first is None and (not np.array_equal(a['continuous_action'],old_a[t]) or not np.array_equal(a['discrete_action'],old_d[t])):
            first=t
        assert np.isfinite(a['continuous_action']).all() and abs(a['continuous_action']).max()<=1 and np.isin(a['discrete_action'],[0,1]).all()
        current,r,term,trunc,_=env.step(validate_action(a,env.action_spec()))
        assert not term and not trunc and r==rewards[-1][0]
        np.testing.assert_array_equal(current[ex],expected[t+1,ex])
        if first is None:
            np.testing.assert_array_equal(current,expected[t+1])
            np.testing.assert_array_equal(rewards[-1],base[t])
        states.append(current.copy())
        actions.append(a['continuous_action'].copy())
        switches.append(a['discrete_action'].copy())
        depth.append(p.floor_reduction)
        if (t+1)%288==0:
            print(t+1,first,flush=True)
    rewards=np.asarray(rewards)
    assert_reward_reconstruction(rewards,weights)
    score=float(-rewards[:,0].mean())
    deltas=(rewards[:,1:]-base[:,1:]).mean(0)*weights
    gains=[1-score/summary['score'],1-score/v22]
    raw=D/(w+'.npz')
    np.savez_compressed(raw,observations=states,actions=actions,discrete=switches,reward=rewards,depth=depth)
    assert all(sha(ROOT/k)==v for k,v in manifest.items())
    g=pr['gate']
    # Count direct changed-command days against a parent driven by identical
    # participant history in the independent verifier; require >=2 here too.
    parent_on_tape=TimedVacantFloorPolicy(meta['meta'],None,meta['config'],timed_floor=False,**parent['options'])
    changed_days=set()
    for t in range(len(rewards)):
        original=parent_on_tape.get_action(states[t])
        if depth[t]>0 and (not np.array_equal(original['continuous_action'],actions[t]) or not np.array_equal(original['discrete_action'],switches[t])):
            changed_days.add(t//288)
    passed=bool(gains[0]>=g['minimum_reduction_vs_joint_cold'] and gains[1]>=g['minimum_reduction_vs_v22_cold'] and deltas[0]<=g['maximum_weighted_comfort_delta_vs_joint'] and len(changed_days)>=g['minimum_changed_nights'])
    write(D/(w+'.json'),dict(pair=[b,w],score=score,joint=summary['score'],v22=v22,relative_reductions=gains,component_deltas=deltas.tolist(),
        first_difference=first,active_days=sorted(p.floor_active_days),changed_command_days_on_parent_replay=sorted(changed_days),
        day_loss_delta=(base[:,0]-rewards[:,0]).reshape(-1,288).mean(1).tolist(),passes_cold_gate=passed,sha256=sha(raw)))
    print(score,gains,deltas,passed,flush=True)


if __name__=='__main__':
    main()
