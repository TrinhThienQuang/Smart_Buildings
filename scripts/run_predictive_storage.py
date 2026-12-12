#!/usr/bin/env python3
"""Reproducible paired rollouts; never alters simulator/reward dynamics."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--building',required=True)
    parser.add_argument('--weather',required=True)
    parser.add_argument('--steps',type=int,default=8640)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--options',default='{}')
    parser.add_argument('--baseline',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import numpy as np
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment,validate_action
    from smart_buildings.learning.thermal_fast_policy import FastThermalLoadPolicy
    from smart_buildings.learning.predictive_storage_policy import PredictiveStoragePolicy
    random.seed(args.seed);np.random.seed(args.seed)
    if (args.output/'summary.json').exists():raise ValueError('Refuse to overwrite completed episode')
    args.output.mkdir(parents=True,exist_ok=True)
    scenario=ROOT/'smart_buildings/training_scenarios'/args.building/args.weather/'config.gin'
    env=load_hybrid_environment(scenario);env.metrics_path=None
    env._occupancy_normalization_constant=125.
    meta=create_building_meta_data(env,scenario.parent)
    cfg=json.loads((ROOT/'configs/frozen_adaptive_champion.json').read_text())
    options=json.loads(args.options)
    policy=(FastThermalLoadPolicy(meta,env.action_spec(),cfg,variant='load_v2') if args.baseline
            else PredictiveStoragePolicy(meta,env.action_spec(),cfg,**options))
    import inspect
    policy_files={Path(inspect.getsourcefile(cls)).resolve() for cls in type(policy).__mro__ if cls is not object}
    files=[*[p for p in (ROOT/'smart_buildings').rglob('*.py') if '/learning/' not in str(p)],*policy_files,ROOT/'smart_buildings/learning/bounded_mass_observer.py',ROOT/'smart_buildings/learning/historical_forcing_forecast.py',ROOT/'smart_buildings/learning/__init__.py',scenario,ROOT/'configs/frozen_adaptive_champion.json',Path(__file__)]
    identities={str(p.relative_to(ROOT)):sha(p) for p in files}
    metadata={'building':args.building,'weather':args.weather,'seed':args.seed,'steps':args.steps,
              'baseline':args.baseline,'options':options,'python':sys.version,
              'packages':{p:importlib.metadata.version(p) for p in ('numpy','scipy','numba','pandas','gymnasium')},
              'sources':identities,'meta':meta,'config':cfg,'weights':env.reward_function.weights}
    def default(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,set):return sorted(v)
        return str(v)
    (args.output/'metadata.json').write_text(json.dumps(metadata,default=default,indent=2))
    (args.output/'source').mkdir(exist_ok=True)
    for p in [ROOT/'smart_buildings/learning'/n for n in ('predictive_storage_policy.py','aligned_band_policy.py','bounded_mass_observer.py','historical_forcing_forecast.py','vacancy_aware_thermal_policy.py','stored_cooling_policy.py','ramped_thermal_policy.py','night_band_thermal_policy.py','economic_thermal_policy.py','thermal_fast_policy.py','thermal_load_policy.py','adaptive_plant_policy.py')]+[Path(__file__)]:
        (args.output/'source'/p.name).write_bytes(p.read_bytes())
    original=env.reward_function.compute_reward
    responses=[]
    def capture(info):
        r=original(info)
        responses.append([r.agent_reward_value,-r.normalized_productivity_regret,
                          r.normalized_energy_cost,r.normalized_carbon_emission])
        return r
    env.reward_function.compute_reward=capture
    obs,_=env.reset(seed=args.seed)
    observations=[obs.copy()];actions=[];discrete=[]
    started=time.monotonic(); policy_cpu_s=0.
    for step in range(args.steps):
        policy_started=time.process_time()
        action=policy.get_action(obs)
        policy_cpu_s+=time.process_time()-policy_started
        a=action['continuous_action'];d=action['discrete_action']
        if not np.isfinite(a).all() or np.max(np.abs(a))>1 or not np.isin(d,[0,1]).all():
            raise ValueError('Invalid raw controller action')
        obs,reward,term,trunc,_=env.step(validate_action(action,env.action_spec()))
        observations.append(obs.copy());actions.append(a.copy());discrete.append(d.copy())
        if (step+1)%288==0:
            status={'steps':step+1,'score':float(abs(np.asarray(responses)[:,0].mean())),
                    'elapsed_s':round(time.monotonic()-started,1),'pid':os.getpid(),
                    'planning_calls':len(policy.planning_records),'nonbaseline_plans':sum(r['selected']!='baseline' for r in policy.planning_records),
                    'planner_cpu_s':policy.planner_cpu_s,'policy_cpu_s':policy_cpu_s}
            temp=args.output/'planning.json.tmp'; temp.write_text(json.dumps(policy.planning_records,indent=2)); temp.replace(args.output/'planning.json')
            (args.output/'progress.json').write_text(json.dumps(status))
            print(json.dumps(status),flush=True)
        if term or trunc:break
    if step+1 != args.steps:raise ValueError('Truncated episode')
    np.savez_compressed(args.output/'trajectory.npz',observations=observations,actions=actions,discrete=discrete,reward=responses)
    r=np.asarray(responses);weights=env.reward_function.weights
    components=r[:,1:].mean(0)*[weights['productivity_weight'],weights['energy_cost_weight'],weights['carbon_emission_weight']]/sum(weights.values())
    if not np.isclose(components.sum(),abs(r[:,0].mean()),rtol=1e-7,atol=1e-10):raise ValueError('Reward mismatch')
    if any(sha(ROOT/p)!=value for p,value in identities.items()):raise ValueError('Sources changed during episode')
    summary={k:metadata[k] for k in ('building','weather','seed','steps','baseline','options')}
    summary.update(score=float(abs(r[:,0].mean())),comfort_loss=float(components[0]),
                   energy_loss=float(components[1]),carbon_loss=float(components[2]),
                   elapsed_s=time.monotonic()-started,policy_cpu_s=policy_cpu_s,planning_calls=len(policy.planning_records),
                   nonbaseline_plans=sum(r['selected']!='baseline' for r in policy.planning_records),
                   planner_cpu_s=policy.planner_cpu_s,planning_first_action_checks=policy.planning_first_action_checks,
                   trajectory_sha256=sha(args.output/'trajectory.npz'),
                   metadata_sha256=sha(args.output/'metadata.json'))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
