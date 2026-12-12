"""Prospective ten-day official feedback screen of fixed learned action ranking."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import json,random,sys
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings')
D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
V79=R/'experiments/evidence/v79-action-residual-20261211'
sys.path[:0]=[str(D),str(R/'experiments/evidence/v81-learned-damper-20261211'),str(V78),str(V79),str(R/'scripts'),str(R)]
from candidate import LearnedTargetPolicy as LearnedDamperPolicy
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data,validate_action
from harness import json_metadata
PAIRS=[('building_train_1','phoenix_5'),('building_train_7','singapore_6')]
N=2880


def check():
    for name,digest in read(D/'manifest.json').items():
        assert sha(Path(name))==digest,name
    assert read(D/'check.json')['passes']


def build(metadata,action_spec=None):
    options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options']
    return LearnedDamperPolicy(metadata['meta'],action_spec,metadata['config'],
        learned_model=read(V79/'portable-model.json'),
        recovery_model=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json'),**options)


def run(index):
    check()
    output=D/f'{PAIRS[index][1]}.json'
    assert not output.exists()
    b,w=PAIRS[index]
    meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')
    if index==0:
        receipt=read(V78/'train/full-phoenix_5.json')
        source=Path(receipt['source'])
        assert sha(source)==receipt['source_hash']
    else:
        receipt=read(V78/'prescreen-singapore_6.json')
        source=Path(receipt['raw'])
        assert sha(source)==receipt['raw_sha256']
    with np.load(source) as z:
        base_obs,base_reward=z['observations'][:N+1],z['reward'][:N]
    random.seed(42);np.random.seed(42)
    scenario=R/f'smart_buildings/training_scenarios/{b}/{w}/config.gin'
    env=load_hybrid_environment(scenario);env.metrics_path=None
    facing=create_building_meta_data(env,scenario.parent)
    assert json.loads(json.dumps(facing,default=json_metadata))==meta['meta']
    p=build(meta,env.action_spec())
    current,_=env.reset(seed=42)
    np.testing.assert_array_equal(current,base_obs[0])
    observations=[current.copy()];actions=[];discrete=[];rewards=[]
    official=env.reward_function.compute_reward
    def capture(info):
        reward=official(info)
        rewards.append([reward.agent_reward_value,-reward.normalized_productivity_regret,reward.normalized_energy_cost,reward.normalized_carbon_emission])
        return reward
    env.reward_function.compute_reward=capture
    names=meta['meta']['observation_field_names']
    exogenous=[i for i,name in enumerate(names) if name.startswith(('hod_','dow_')) or name in ('num_occupants','comfort_mode_now','comfort_mode_soon') or 'outside_air_temperature' in name]
    for t in range(N):
        cmd=p.get_action(current)
        a,d=cmd['continuous_action'],cmd['discrete_action']
        assert np.isfinite(a).all() and (abs(a)<=1).all() and np.isin(d,[0,1]).all()
        current,reward,term,trunc,_=env.step(validate_action(cmd,env.action_spec()))
        assert not term and not trunc and reward==rewards[-1][0]
        np.testing.assert_array_equal(current[exogenous],base_obs[t+1,exogenous])
        observations.append(current.copy());actions.append(a.copy());discrete.append(d.copy())
        if (t+1)%576==0:print(w,t+1,p.changed_calls,flush=True)
    o,a,d,r=[np.asarray(v) for v in (observations,actions,discrete,rewards)]
    verifier=build(meta)
    for t in range(N):
        cmd=verifier.get_action(o[t])
        np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    assert_reward_reconstruction(r,weights)
    assert_reward_reconstruction(base_reward,weights)
    check()
    raw=output.with_suffix('.npz')
    np.savez_compressed(raw,observations=o,actions=a,discrete=d,reward=r)
    score=float(-r[:,0].mean());baseline=float(-base_reward[:,0].mean())
    result=dict(pair=[b,w],steps=N,score=score,baseline=baseline,gain=1-score/baseline,
        component_deltas=((r[:,1:].mean(0)-base_reward[:,1:].mean(0))*weights).tolist(),
        evaluated=p.evaluated_calls,changed=p.changed_calls,exact_replayed_commands=N,
        baseline_source=str(source),baseline_sha256=sha(source),raw_sha256=sha(raw),manifest_sha256=sha(D/'manifest.json'))
    write(output,result);print(result,flush=True)


if __name__=='__main__':run(int(sys.argv[1]))
