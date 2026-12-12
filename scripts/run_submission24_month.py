"""Measure a standalone controller with actual, unchanged official feedback."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
os.environ['MPLCONFIGDIR']='/tmp/smart-buildings-month24-mpl'
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time
import types
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,set):return sorted(value)
    raise TypeError(type(value).__name__)


def write(path,value):
    path.write_text(json.dumps(value,indent=2,default=serial)+'\n')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--controller',required=True,type=Path)
    parser.add_argument('--building',required=True)
    parser.add_argument('--weather',required=True)
    parser.add_argument('--steps',type=int,default=8640)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data,validate_action
    from absl import logging
    logging.set_verbosity(logging.ERROR)
    assert 0<args.steps<=8640 and args.seed==42
    target=args.output
    target.parent.mkdir(parents=True,exist_ok=True)
    assert target.suffix=='.json'
    if target.exists() or target.with_suffix('.npz').exists():
        raise FileExistsError(target)
    reference=ROOT/f'results/vacancy-thermal-20261208/full-{args.building}-{args.weather}'
    ref_meta=json.loads((reference/'metadata.json').read_text())
    ref_summary=json.loads((reference/'summary.json').read_text())
    assert ref_meta['seed']==args.seed and ref_summary['steps']>=args.steps
    assert sha(reference/'trajectory.npz')==ref_summary['trajectory_sha256']
    with np.load(reference/'trajectory.npz',allow_pickle=False) as z:
        ref_obs=z['observations'][:args.steps+1].copy()
        ref_reward=z['reward'][:args.steps].copy()
    controller=args.controller.resolve()
    bindings={str(controller):sha(controller),str(Path(__file__).resolve()):sha(Path(__file__))}
    for path in (ROOT/'smart_buildings/smart_control').rglob('*.py'):
        bindings[str(path)]=sha(path)
    for path in [ROOT/'smart_buildings/evaluate.py',ROOT/f'smart_buildings/training_scenarios/{args.building}/{args.weather}/config.gin']:
        bindings[str(path)]=sha(path)
    module=types.ModuleType('measured_controller24')
    sys.modules[module.__name__]=module
    exec(compile(controller.read_text(),str(controller),'exec'),module.__dict__)
    random.seed(args.seed);np.random.seed(args.seed)
    started=time.monotonic()
    scenario=ROOT/f'smart_buildings/training_scenarios/{args.building}/{args.weather}/config.gin'
    env=load_hybrid_environment(scenario);env.metrics_path=None
    meta=create_building_meta_data(env,scenario.parent)
    assert json.loads(json.dumps(meta,default=serial))==ref_meta['meta']
    policy=module.make_policy(meta,env.action_spec())
    observation,_=env.reset(seed=args.seed)
    np.testing.assert_array_equal(observation,ref_obs[0])
    exogenous=[i for i,name in enumerate(meta['observation_field_names']) if name.startswith(('hod_','dow_')) or name in ['num_occupants','comfort_mode_now','comfort_mode_soon'] or 'outside_air_temperature' in name]
    rewards=[]
    official=env.reward_function.compute_reward
    def capture(info):
        r=official(info)
        rewards.append([r.agent_reward_value,-r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission])
        return r
    env.reward_function.compute_reward=capture
    observations=[observation.copy()];actions=[];discrete=[]
    write(target.with_suffix('.inputs.json'),dict(controller=str(controller),pair=[args.building,args.weather],steps=args.steps,seed=args.seed,meta=meta,bindings=bindings,baseline_v22_source=str(reference/'trajectory.npz'),baseline_v22_sha256=ref_summary['trajectory_sha256']))
    for step in range(args.steps):
        action=policy.get_action(observation)
        a,d=action['continuous_action'],action['discrete_action']
        assert a.dtype==np.float32 and d.dtype==np.int32
        assert a.shape==(meta['n_continuous_action'],) and d.shape==(meta['n_discrete_action'],)
        assert np.isfinite(a).all() and np.max(np.abs(a))<=1 and np.isin(d,[0,1]).all()
        observation,value,term,trunc,_=env.step(validate_action(action,env.action_spec()))
        assert len(rewards)==step+1 and value==rewards[-1][0]
        assert not ((term or trunc) and step+1<args.steps)
        np.testing.assert_array_equal(observation[exogenous],ref_obs[step+1,exogenous])
        observations.append(observation.copy());actions.append(a.copy());discrete.append(d.copy())
        if (step+1)%864==0:
            progress=dict(pair=[args.building,args.weather],steps=step+1,total_steps=args.steps,elapsed_seconds=time.monotonic()-started)
            write(target.with_suffix('.progress.json'),progress);print(json.dumps(progress),flush=True)
    reward=np.asarray(rewards)
    weights=np.array([env.reward_function.weights[k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    np.testing.assert_allclose(reward[:,0],-reward[:,1:]@weights,rtol=2e-6,atol=1e-7)
    for name,digest in bindings.items():assert sha(Path(name))==digest,name
    raw=target.with_suffix('.npz')
    np.savez_compressed(raw,observations=observations,actions=actions,discrete=discrete,reward=reward)
    score=float(-reward[:,0].mean());baseline=float(-ref_reward[:,0].mean())
    counters={key:getattr(policy,key) for key in ['pooled_gain_calls','pooled_gain_room_calls','arrival_expired_calls','reserve_zone_calls'] if hasattr(policy,key)}
    result=dict(pair=[args.building,args.weather],steps=args.steps,seed=args.seed,score=score,baseline_v22=baseline,gain_vs_v22=1-score/baseline,
                components=(reward[:,1:].mean(0)*weights).tolist(),component_deltas_vs_v22=((reward[:,1:].mean(0)-ref_reward[:,1:].mean(0))*weights).tolist(),
                raw_sha256=sha(raw),controller_sha256=sha(controller),runner_sha256=sha(Path(__file__)),inputs_sha256=sha(target.with_suffix('.inputs.json')),
                baseline_v22_sha256=ref_summary['trajectory_sha256'],identical_initial_and_exogenous=True,
                elapsed_seconds=time.monotonic()-started,python=sys.version,packages={p:importlib.metadata.version(p) for p in ['numpy','numba','scipy','pandas','gymnasium']},
                counters=counters,submission_modified=False,public_score=False)
    write(target,result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
