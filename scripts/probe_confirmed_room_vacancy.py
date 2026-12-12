"""Privileged simulated intervention on V22; research-only and not a policy export."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import importlib.metadata
import random
import sys
import shutil
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode,assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data,validate_action
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v50-room-vacancy-branch-20261211'


def run(name,pr):
    assert shutil.disk_usage(ROOT).free>=8*2**30
    audit=ROOT/'results/v23-audit-20261209'/name
    sm,am=read(audit/'summary.json'),read(audit/'metadata.json')
    assert sha(audit/'metadata.json')==sm['metadata_sha256']
    assert sha(audit/'diagnostics.npz')==sm['diagnostics_sha256']
    ref=ROOT/am['reference_profile']
    s,meta,expected,baseline=episode(ref,read(ref/'summary.json')['options'],8640)
    assert s['trajectory_sha256']==am['reference_trajectory_sha256']
    assert meta['python']==sys.version and all(importlib.metadata.version(k)==v for k,v in meta['packages'].items())
    with np.load(audit/'diagnostics.npz',allow_pickle=False) as raw:
        counts=raw['zone_occupancy']
    ahead=np.lib.stride_tricks.sliding_window_view(counts,12,axis=0).max(axis=2)==0
    random.seed(pr['seed'])
    np.random.seed(pr['seed'])
    scenario=ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env=load_hybrid_environment(scenario)
    env.metrics_path=None
    p=VacancyAwareThermalPolicy(create_building_meta_data(env,scenario.parent),env.action_spec(),meta['config'],**meta['options'])
    rooms=[z['vav_id'].replace('VAV_','room_') for z in p.zones]
    assert rooms==am['zone_order']
    room_index={z['vav_id']:i for i,z in enumerate(p.zones)}
    parent_band=p._zone_sensor_band
    parent_reward=env.reward_function.compute_reward
    rewards,actions,switches=[],[],[]
    def offset(obs,zone,lo,hi):
        lower,upper=parent_band(obs,zone,lo,hi)
        if mask[room_index[zone['vav_id']]]:
            return lower-2.,upper+2.
        return lower,upper
    def capture(info):
        actual=np.array([info.zone_reward_infos[r].average_occupancy for r in rooms])
        np.testing.assert_array_equal(actual,counts[t])
        v=parent_reward(info)
        rewards.append([v.agent_reward_value,-v.normalized_productivity_regret,v.normalized_energy_cost,v.normalized_carbon_emission])
        return v
    p._zone_sensor_band=offset
    env.reward_function.compute_reward=capture
    n=pr['active_steps']+pr['repayment_steps']
    masks=np.zeros((n,len(rooms)),bool)
    names=meta['meta']['observation_field_names']
    ex=[i for i,k in enumerate(names) if k.startswith(('hod_','dow_')) or k in ('comfort_mode_now','comfort_mode_soon','num_occupants') or 'outside_air_temperature' in k]
    current,_=env.reset(seed=pr['seed'])
    np.testing.assert_array_equal(current,expected[0])
    obs=[current.copy()]
    started=False
    for t in range(n):
        mask=masks[t]
        if t<pr['active_steps'] and current[p.comfort_now_idx]>.5 and counts[t].sum()>0:
            mask[:]=ahead[t]
        started|=bool(mask.any())
        a=p.get_action(current)
        assert np.isfinite(a['continuous_action']).all() and abs(a['continuous_action']).max()<=1 and np.isin(a['discrete_action'],[0,1]).all()
        current,r,term,trunc,_=env.step(validate_action(a,env.action_spec()))
        assert not term and not trunc and r==rewards[-1][0]
        np.testing.assert_array_equal(current[ex],expected[t+1,ex])
        if not started:
            np.testing.assert_array_equal(current,expected[t+1])
            np.testing.assert_array_equal(rewards[-1],baseline[t])
        actions.append(a['continuous_action'].copy())
        switches.append(a['discrete_action'].copy())
        obs.append(current.copy())
        if (t+1)%288==0:
            print(name,t+1,flush=True)
    rewards=np.asarray(rewards)
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    weights/=weights.sum()
    assert_reward_reconstruction(rewards,weights)
    base=float(-baseline[:n,0].mean())
    score=float(-rewards[:,0].mean())
    components=(rewards[:,1:]-baseline[:n,1:]).mean(0)*weights
    raw=D/(name+'.npz')
    np.savez_compressed(raw,observations=obs,actions=actions,discrete=switches,reward=rewards,mask=masks)
    result=dict(name=name,score=score,base=base,gain=1-score/base,component_deltas=components.tolist(),
                active_calls=int(masks.sum()),repayment_delta=float((baseline[pr['active_steps']:n,0]-rewards[pr['active_steps']:,0]).mean()),
                raw_sha256=sha(raw),exogenous_and_all_zone_counts_verified=True)
    write(D/(name+'.json'),result)
    return result


def main():
    pr=read(D/'protocol.json')
    assert all(sha(ROOT/f)==h for f,h in read(D/'manifest.json').items())
    rows=[]
    for name in pr['audits']:
        # Separate processes protect simulator configuration between weather cases.
        if len(sys.argv)>1 and name==sys.argv[1]:
            assert not (D/(name+'.json')).exists()
            print(run(name,pr),flush=True)
            return
    assert len(sys.argv)==1
    for name in pr['audits']:
        row=read(D/(name+'.json'))
        assert sha(D/(name+'.npz'))==row['raw_sha256']
        rows.append(row)
    gain=1-sum(r['score'] for r in rows)/sum(r['base'] for r in rows)
    g=pr['gate']
    passed=gain>=g['minimum_pooled_reduction'] and all(r['gain']>g['minimum_pair_reduction'] and r['component_deltas'][0]<=g['maximum_absolute_pair_comfort_increase'] and r['active_calls']>=g['minimum_room_calls_each'] for r in rows)
    write(D/'report.json',dict(rows=rows,pooled_gain=gain,passes=passed,public_score=False))
    print(gain,passed,flush=True)


if __name__=='__main__':
    main()
