"""Small physical reward search around the frozen notebook24 allocator.

Candidate parameters are selected on training climates. Evaluation climates
must remain separate. This script never builds a submission notebook.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
os.environ['MPLCONFIGDIR']='/tmp/smart-buildings-economics24-mpl'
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
OUT=ROOT/'experiments/evidence/v98-economic-effort-20261211'
BASE=ROOT/'experiments/evidence/final24-local-audit-20261211/frozen_controller.py'
CASES=[('building_train_1','fairbanks_1'),('building_train_1','phoenix_5')]
REFERENCES=[
    ROOT/'experiments/evidence/submission28-adaptive-opening-20261211/screen-adaptive-building_train_1-fairbanks_1',
    ROOT/'experiments/evidence/submission27-opening-reserve-20261211/screen-reserve-building_train_1-phoenix_5']
FACTORS={'half':.5,'double':2.}
STEPS=2016


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x))+'\n')


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=OUT/'protocol.json'
    if plan.exists():
        raise FileExistsError(plan)
    sources={}
    for label,factor in FACTORS.items():
        source=BASE.read_text()
        assert source.count('/6000')==2 and source.count('/10000')==2
        source=source.replace('/6000',f'/{6000/factor!r}').replace('/10000',f'/{10000/factor!r}')
        target=OUT/f'controller-{label}.py'
        target.write_text(source)
        sources[str(target.relative_to(ROOT))]=sha(target)
    write(plan,dict(
        hypothesis='The existing approximate, one-interval allocator objective may prefer an inefficient pattern of full correction versus off. Coarse energy-price changes test the physical long-run tradeoff.',
        variants=FACTORS,cases=CASES,steps=STEPS,seed=42,
        selection='Select lowest pooled actual weighted loss only if at least 1% lower than notebook24, both climates improve, no additional comfort component above 0.0002 per case. Otherwise reject.',
        validation='A passing setting requires unchanged longer episodes and separate climates/seeds before a notebook is produced. No forecast or proxy result qualifies a submission.',
        base_sha256=sha(BASE),runner_sha256=sha(Path(__file__)),sources=sources,
        submission_modified=False,public_score=False))
    print(json.dumps(dict(prepared=True,sources=sources)),flush=True)


def load(label):
    mod=types.ModuleType('economic24_'+label)
    sys.modules[mod.__name__]=mod
    exec(compile((OUT/f'controller-{label}.py').read_text(),label,'exec'),mod.__dict__)
    return mod


def run(label,index):
    from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data,validate_action
    from absl import logging
    logging.set_verbosity(logging.ERROR)
    plan=json.loads((OUT/'protocol.json').read_text())
    assert plan['runner_sha256']==sha(Path(__file__)) and plan['base_sha256']==sha(BASE)
    for name,digest in plan['sources'].items():
        assert sha(ROOT/name)==digest
    target=OUT/f'{label}-{index}.json'
    if target.exists():
        raise FileExistsError(target)
    building,weather=CASES[index]
    ref=REFERENCES[index]
    report=json.loads(ref.with_suffix('.json').read_text())
    assert report['raw_sha256']==sha(ref.with_suffix('.npz'))
    with np.load(ref.with_suffix('.npz'),allow_pickle=False) as z:
        baseline_obs=z['observations'][:STEPS+1].copy()
        baseline_reward=z['reward'][:STEPS].copy()
    random.seed(42);np.random.seed(42)
    started=time.monotonic()
    scenario=ROOT/f'smart_buildings/training_scenarios/{building}/{weather}/config.gin'
    env=load_hybrid_environment(scenario);env.metrics_path=None
    meta=create_building_meta_data(env,scenario.parent)
    mod=load(label);policy=mod.make_policy(meta,env.action_spec())
    observation,_=env.reset(seed=42)
    np.testing.assert_array_equal(observation,baseline_obs[0])
    exogenous=[i for i,name in enumerate(meta['observation_field_names']) if name.startswith(('hod_','dow_')) or name in ['num_occupants','comfort_mode_now','comfort_mode_soon'] or 'outside_air_temperature' in name]
    rewards=[]
    original=env.reward_function.compute_reward
    def capture(info):
        response=original(info)
        rewards.append([response.agent_reward_value,-response.normalized_productivity_regret,response.normalized_energy_cost,response.normalized_carbon_emission])
        return response
    env.reward_function.compute_reward=capture
    observations=[observation.copy()];actions=[];discrete=[]
    for step in range(STEPS):
        action=policy.get_action(observation)
        a,d=action['continuous_action'],action['discrete_action']
        assert a.dtype==np.float32 and d.dtype==np.int32 and np.isfinite(a).all()
        assert np.max(np.abs(a))<=1 and np.isin(d,[0,1]).all()
        observation,value,term,trunc,_=env.step(validate_action(action,env.action_spec()))
        assert not (term or trunc) and value==rewards[-1][0]
        np.testing.assert_array_equal(observation[exogenous],baseline_obs[step+1,exogenous])
        observations.append(observation.copy());actions.append(a.copy());discrete.append(d.copy())
        if (step+1)%576==0:
            progress=dict(label=label,pair=[building,weather],steps=step+1,elapsed_seconds=time.monotonic()-started)
            write(target.with_suffix('.progress.json'),progress);print(json.dumps(progress),flush=True)
    rewards=np.asarray(rewards)
    weights=np.array([env.reward_function.weights[k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    np.testing.assert_allclose(rewards[:,0],-rewards[:,1:]@weights,rtol=2e-6,atol=1e-7)
    raw=target.with_suffix('.npz')
    np.savez_compressed(raw,observations=observations,actions=actions,discrete=discrete,reward=rewards)
    score=float(-rewards[:,0].mean());baseline=float(-baseline_reward[:,0].mean())
    result=dict(label=label,pair=[building,weather],steps=STEPS,seed=42,score=score,baseline24=baseline,gain=1-score/baseline,
                components=(rewards[:,1:].mean(0)*weights).tolist(),component_deltas=((rewards[:,1:].mean(0)-baseline_reward[:,1:].mean(0))*weights).tolist(),
                raw_sha256=sha(raw),baseline_sha256=report['raw_sha256'],controller_sha256=sha(OUT/f'controller-{label}.py'),
                protocol_sha256=sha(OUT/'protocol.json'),runner_sha256=sha(Path(__file__)),scenario_sha256=sha(scenario),
                elapsed_seconds=time.monotonic()-started,python=sys.version,packages={p:importlib.metadata.version(p) for p in ['numpy','numba','pandas']},
                identical_initial_and_exogenous=True,scope='Seven-day training-climate physical screen; not a Kaggle score or submission qualification.')
    write(target,result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--variant',choices=FACTORS)
    parser.add_argument('--case',type=int,choices=range(len(CASES)))
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:run(args.variant,args.case)
