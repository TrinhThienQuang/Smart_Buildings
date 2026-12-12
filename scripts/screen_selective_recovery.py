"""Official cold feedback/repayment experiment for the V57 participant-only predictor."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import random
import shutil
import sys
import importlib.metadata
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode,assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment,validate_action
from smart_buildings.learning.selective_recovery_policy import SelectiveRecoveryPolicy

D=ROOT/'experiments/evidence/v58-selective-recovery-20261211'
V56=ROOT/'experiments/evidence/v56-attended-repayment-20261211'


def main():
    assert shutil.disk_usage(ROOT).free>=8*2**30 and not (D/'report.json').exists()
    manifest=read(D/'manifest.json')
    assert all(sha(ROOT/k)==v for k,v in manifest.items())
    pr=read(V56/'protocol.json')
    n,steps=pr['known_prefix'],pr['steps']
    parent=read(ROOT/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
    j=ROOT/'results/v32-joint-without-pressure-20261210'/pr['profile']
    _,m,_,_=episode(j,parent['options'],n)
    assert m['python']==sys.version and all(importlib.metadata.version(k)==v for k,v in m['packages'].items())
    old=ROOT/'experiments/evidence/v54-timed-vacant-floor-20261211'
    assert sha(old/'fairbanks_1.npz')==read(old/'fairbanks_1.json')['sha256']
    with np.load(old/'fairbanks_1.npz') as z:
        old_obs,old_actions,old_switch,old_reward=[z[k] for k in ('observations','actions','discrete','reward')]
    v=ROOT/parent['reference_roots']['v22']/('full-'+m['building']+'-'+m['weather'])
    _,_,reference,vreward=episode(v,read(v/'summary.json')['options'],8640)
    random.seed(pr['seed'])
    np.random.seed(pr['seed'])
    scenario=ROOT/'smart_buildings/training_scenarios'/m['building']/m['weather']/'config.gin'
    env=load_hybrid_environment(scenario)
    env.metrics_path=None
    p=SelectiveRecoveryPolicy(create_building_meta_data(env,scenario.parent),env.action_spec(),m['config'],
                              recovery_model=read(D/'model.json'),**parent['options'])
    rewards,counts,actions,disc,changed=[],[],[],[],[]
    orig=env.reward_function.compute_reward
    def capture(info):
        r=orig(info)
        rewards.append([r.agent_reward_value,-r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission])
        counts.append(sum(z.average_occupancy for z in info.zone_reward_infos.values()))
        return r
    env.reward_function.compute_reward=capture
    obs,_=env.reset(seed=pr['seed'])
    tape=[obs.copy()]
    names=m['meta']['observation_field_names']
    ex=[i for i,k in enumerate(names) if k.startswith(('hod_','dow_')) or k in ('comfort_mode_now','comfort_mode_soon','num_occupants') or 'outside_air_temperature' in k]
    first=None
    for t in range(steps):
        if t==n:
            p.enable_recovery=p.timed_floor=False
        prev=p.risk_changes
        a=p.get_action(obs)
        changed.append(p.risk_changes-prev)
        if t<n and first is None and any(not np.array_equal(x,y) for x,y in ((a['continuous_action'],old_actions[t]),(a['discrete_action'],old_switch[t]))):
            first=t
        assert abs(a['continuous_action']).max()<=1 and np.isfinite(a['continuous_action']).all() and np.isin(a['discrete_action'],[0,1]).all()
        obs,r,term,trunc,_=env.step(validate_action(a,env.action_spec()))
        assert not term and not trunc and r==rewards[-1][0]
        np.testing.assert_array_equal(obs[ex],reference[t+1,ex])
        if first is None and t<n:
            np.testing.assert_array_equal(obs,old_obs[t+1])
            np.testing.assert_array_equal(rewards[-1],old_reward[t])
        tape.append(obs.copy())
        actions.append(a['continuous_action'].copy())
        disc.append(a['discrete_action'].copy())
        if (t+1)%576==0:
            print(t+1,p.risk_changes,first,flush=True)
    assert all(sha(ROOT/k)==v for k,v in manifest.items())
    w=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);w/=w.sum()
    rewards=np.stack(rewards)
    assert_reward_reconstruction(rewards,w)
    score=float(-rewards[:,0].mean())
    raw=D/'fairbanks_1.npz'
    np.savez_compressed(raw,observations=tape,actions=actions,discrete=disc,reward=rewards,occupancy=counts,changed=changed)
    refs={}
    for arm in ('joint','timed'):
        ref=read(V56/(arm+'.json'))
        assert ref['prefix_verified']==n and ref['steps']==steps and sha(V56/(arm+'.npz'))==ref['raw_sha256']
        with np.load(V56/(arm+'.npz')) as z:
            np.testing.assert_array_equal(counts,z['occupancy'])
        refs[arm]=ref
    comfort_delta=float(rewards[:,1].mean()*w[0]-refs['joint']['components'][0])
    v22=float(-vreward[:steps,0].mean())
    gains={k:1-score/vv for k,vv in [('v32',refs['joint']['score']),('v54',refs['timed']['score']),('v22',v22)]}
    effected=[issue for issue,_,_ in p.risk_issues if np.sum(changed[issue:issue+24])>0]
    checks=dict(gain_v32=gains['v32']>=.01,gain_v22=gains['v22']>=.05,gain_v54=gains['v54']>0,
                comfort=comfort_delta<=.00002,coverage=len(effected)>=2)
    write(D/'report.json',dict(score=score,gains=gains,comfort_delta_vs_v32=comfort_delta,first_action_difference_vs_v54=first,
                               weighted_components=(rewards[:,1:].mean(0)*w).tolist(),v22_score=v22,
                               issues=p.risk_issues,effective_issue_steps=effected,effective_room_calls=sum(changed),
                               checks=checks,passes=all(checks.values()),raw_sha256=sha(raw)))
    print(score,gains,checks,flush=True)


if __name__=='__main__':
    main()
