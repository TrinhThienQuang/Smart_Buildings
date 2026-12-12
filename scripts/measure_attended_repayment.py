"""Paired V54 diagnostic including two additional attended recovery days."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import shutil
import random
import importlib.metadata
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode,assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment,validate_action
from smart_buildings.learning.timed_vacant_floor_policy import TimedVacantFloorPolicy
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy
D=ROOT/'experiments/evidence/v56-attended-repayment-20261211'


def main():
    pr=read(D/'protocol.json')
    assert all(sha(ROOT/k)==v for k,v in read(D/'manifest.json').items())
    arm=sys.argv[1]
    assert arm in ('joint','timed') and not (D/(arm+'.json')).exists() and shutil.disk_usage(ROOT).free>=8*2**30
    old=ROOT/'experiments/evidence/v54-timed-vacant-floor-20261211'
    parent=read(ROOT/read(old/'protocol.json')['parent'])
    j=ROOT/'results/v32-joint-without-pressure-20261210'/pr['profile']
    s,m,_,_=episode(j,parent['options'],pr['known_prefix'])
    assert m['python']==sys.version and all(importlib.metadata.version(k)==v for k,v in m['packages'].items())
    prefix=old/'fairbanks_1.npz' if arm=='timed' else j/'trajectory.npz'
    assert sha(prefix)==(read(old/'fairbanks_1.json')['sha256'] if arm=='timed' else s['trajectory_sha256'])
    with np.load(prefix,allow_pickle=False) as z:
        o,a,d,r=[z[k] for k in ('observations','actions','discrete','reward')]
    v=ROOT/parent['reference_roots']['v22']/('full-'+m['building']+'-'+m['weather'])
    _,_,exog_obs,v22_reward=episode(v,read(v/'summary.json')['options'],8640)
    random.seed(pr['seed'])
    np.random.seed(pr['seed'])
    config=ROOT/'smart_buildings/training_scenarios'/m['building']/m['weather']/'config.gin'
    env=load_hybrid_environment(config)
    env.metrics_path=None
    policy_class=JointEnergyPolicy if arm=='joint' else TimedVacantFloorPolicy
    p=policy_class(create_building_meta_data(env,config.parent),env.action_spec(),m['config'],**parent['options'])
    current,_=env.reset(seed=pr['seed'])
    np.testing.assert_array_equal(current,o[0])
    rewards,occupancy=[],[]
    suffix_obs,suffix_actions,suffix_discrete=[],[],[]
    official=env.reward_function.compute_reward
    def capture(info):
        v=official(info)
        rewards.append([v.agent_reward_value,-v.normalized_productivity_regret,v.normalized_energy_cost,v.normalized_carbon_emission])
        occupancy.append(sum(z.average_occupancy for z in info.zone_reward_infos.values()))
        return v
    env.reward_function.compute_reward=capture
    names=m['meta']['observation_field_names']
    ex=[i for i,k in enumerate(names) if k.startswith(('hod_','dow_')) or k in ('comfort_mode_now','comfort_mode_soon','num_occupants') or 'outside_air_temperature' in k]
    n=pr['known_prefix']
    for t in range(pr['steps']):
        if t==n:
            suffix_obs.append(current.copy())
            if arm=='timed':
                p.timed_floor=False
        cmd=p.get_action(current)
        assert np.isfinite(cmd['continuous_action']).all() and abs(cmd['continuous_action']).max()<=1 and np.isin(cmd['discrete_action'],[0,1]).all()
        current,rew,term,trunc,_=env.step(validate_action(cmd,env.action_spec()))
        assert rew==rewards[-1][0] and not term and not trunc
        if t<n:
            np.testing.assert_array_equal(cmd['continuous_action'],a[t])
            np.testing.assert_array_equal(cmd['discrete_action'],d[t])
            np.testing.assert_array_equal(current,o[t+1])
            np.testing.assert_array_equal(rewards[-1],r[t])
        else:
            suffix_obs.append(current.copy())
            suffix_actions.append(cmd['continuous_action'])
            suffix_discrete.append(cmd['discrete_action'])
        np.testing.assert_array_equal(current[ex],exog_obs[t+1,ex])
        if (t+1)%576==0:
            print(arm,t+1,flush=True)
    w=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    w/=w.sum()
    rewards=np.stack(rewards)
    assert_reward_reconstruction(rewards,w)
    occ=np.array(occupancy)
    after=occ[n:].reshape(-1,288)
    assert (after.max(1)>0).all()
    raw=D/(arm+'.npz')
    np.savez_compressed(raw,observations=suffix_obs,actions=suffix_actions,discrete=suffix_discrete,
                        reward=rewards[n:],occupancy=occ,temperature_indices=p.t_indices,
                        room_std=p._zone_std)
    row=dict(arm=arm,prefix_verified=n,steps=pr['steps'],score=float(-rewards[:,0].mean()),
             extension_score=float(-rewards[n:,0].mean()),components=(rewards[:,1:].mean(0)*w).tolist(),
             extension_components=(rewards[n:,1:].mean(0)*w).tolist(),v22_score=float(-v22_reward[:len(rewards),0].mean()),
             attended_counts_per_extension_day=after.max(1).tolist(),raw_sha256=sha(raw))
    write(D/(arm+'.json'),row)
    print(row,flush=True)


if __name__=='__main__':
    main()
