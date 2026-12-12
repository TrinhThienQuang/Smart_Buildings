"""Paired synthetic challenges and monthly development qualification following V63."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import importlib.metadata
import random
import sys
import shutil
from pathlib import Path
import numpy as np
from qualify_layout_panel import ROOT,read,write,sha,episode,assert_reward_reconstruction,policy,parity,KEYS,P,COLD
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment,validate_action

D=ROOT/'experiments/evidence/v65-layout-transfer-20261211'
TRAIN=ROOT/'experiments/evidence/v63-layout-panel-20261211'
THERMAL=ROOT/'experiments/evidence/v26-aligned-stress-20261210/protocol.json'
SPARSE=ROOT/'experiments/synthetic/v31-sparse-arrival-20261210/manifest.json'
DEV=ROOT/'experiments/evidence/v27-aligned-development-20261210/protocol.json'


def design(stage,index):
    if stage=='dev':
        b,w=read(DEV)['pairs'][index]
        folder=ROOT/P['reference_roots']['v22']/f'full-{b}-{w}'
        return w,b,w,ROOT/'smart_buildings/training_scenarios'/b/w/'config.gin',8640,folder
    if index<4:
        case=read(THERMAL)['cases'][index]
        for file,digest in read(ROOT/'experiments/synthetic/v23-20261209/asset_bindings.json').items():
            assert sha(Path(file))==digest
        b,w=Path(case['prototype']).parts[-2:]
        folder=ROOT/'results/v23-stress-20261209'/('v22-'+case['name'])
        n=2880
    else:
        case=read(SPARSE)['cases'][index-4]
        b,w=case['building'],case['weather']
        assert sha(ROOT/case['prototype']/'config.gin')==case['prototype_config_sha256']
        for file,digest in case['assets'].items():
            assert sha(ROOT/file)==digest
        folder=None
        n=4608
    config=ROOT/case['config']
    assert sha(config)==case['config_sha256']
    for name in ('floor_plan.npy','zone_map.npy','config.yaml'):
        assert sha(config.parent/name)==sha(ROOT/case['prototype']/name)
    return case['name'],b,w,config,n,folder


def sources():
    assert all(sha(ROOT/k)==v for k,v in read(D/'manifest.json').items())


def run(stage,index,control):
    assert stage in ('stress','dev') and control in ('v22','candidate')
    sources()
    assert read(TRAIN/'full-panel.json')['passes']
    if stage=='dev':
        assert read(D/'stress-panel.json')['passes']
    name,b,w,config,n,folder=design(stage,index)
    label=f'{stage}-{name}-{control}'
    assert not (D/(label+'.json')).exists() and shutil.disk_usage(ROOT).free>8*2**30
    reference=ROOT/P['reference_roots']['v22']/f'full-{b}-{w}'
    meta=read(reference/'metadata.json')
    assert meta['python']==sys.version and all(importlib.metadata.version(k)==v for k,v in meta['packages'].items())
    assert read(ROOT/'configs/frozen_adaptive_champion.json')==meta['config']
    base=None
    base_hash=None
    if folder is not None:
        assert control=='candidate'
        sm,m,o,r=episode(folder,read(folder/'summary.json')['options'],n)
        base=(o,r)
        base_hash=sm['trajectory_sha256']
        assert m['seed']==42 and m['weights']==meta['weights'] and m['config']==meta['config'] and m['meta']==meta['meta']
        if stage=='stress':
            assert m['sources'][str(config.relative_to(ROOT))]==sha(config)
    elif control=='candidate':
        receipt=read(D/f'{stage}-{name}-v22.json')
        path=D/f'{stage}-{name}-v22.npz'
        base_hash=sha(path)
        assert receipt['sha256']==base_hash and receipt['config_sha256']==sha(config)
        with np.load(path) as z:
            base=z['observations'],z['reward']
    random.seed(42)
    np.random.seed(42)
    env=load_hybrid_environment(config)
    env.metrics_path=None
    facing=create_building_meta_data(env,config.parent)
    assert facing['observation_field_names']==meta['meta']['observation_field_names']
    for key in ('floor_plan','zone_map','ahu_zone_assignments','comfort_temp_window','eco_temp_window'):
        if key=='ahu_zone_assignments':
            assert facing[key]==meta['meta'][key]
        else:
            np.testing.assert_array_equal(facing[key],meta['meta'][key])
    def build(md):
        if control=='candidate':
            return policy(md,meta['config'],env.action_spec())
        return VacancyAwareThermalPolicy(md,env.action_spec(),meta['config'],**meta['options'])
    p=build(facing)
    if control=='candidate':
        assert p.layout is not None
    obs,_=env.reset(seed=42)
    if base:
        np.testing.assert_array_equal(obs,base[0][0])
    names=facing['observation_field_names']
    ex=[i for i,k in enumerate(names) if k.startswith(('hod_','dow_')) or k in ('comfort_mode_now','comfort_mode_soon','num_occupants') or 'outside_air_temperature' in k]
    o,a,d,r=[obs.copy()],[],[],[]
    official=env.reward_function.compute_reward
    def capture(info):
        v=official(info)
        r.append([v.agent_reward_value,-v.normalized_productivity_regret,v.normalized_energy_cost,v.normalized_carbon_emission])
        return v
    env.reward_function.compute_reward=capture
    for t in range(n):
        cmd=p.get_action(obs)
        cont,disc=cmd['continuous_action'],cmd['discrete_action']
        assert np.isfinite(cont).all() and abs(cont).max()<=1 and np.isin(disc,[0,1]).all()
        obs,rew,term,trunc,_=env.step(validate_action(cmd,env.action_spec()))
        assert rew==r[-1][0] and not term and not trunc
        if base:
            np.testing.assert_array_equal(obs[ex],base[0][t+1,ex])
        o.append(obs.copy())
        a.append(cont.copy())
        d.append(disc.copy())
        if (t+1)%576==0:
            print(label,t+1,flush=True)
    tape=[np.asarray(x) for x in (o,a,d,r)]
    wts=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    wts/=wts.sum()
    assert_reward_reconstruction(tape[3],wts)
    assert parity(build(facing),tape) is None
    score=float(-tape[3][:,0].mean())
    comp=tape[3][:,1:].mean(0)*wts
    raw=D/(label+'.npz')
    np.savez_compressed(raw,**dict(zip(KEYS,tape)))
    sources()
    result=dict(label=label,case=name,pair=[b,w],steps=n,sha256=sha(raw),config_sha256=sha(config),
                score=score,components=comp.tolist(),control=control,replayed_commands=n)
    if base:
        base_score=float(-base[1][:,0].mean())
        result.update(baseline=base_score,baseline_sha256=base_hash,gain=1-score/base_score,
                      component_deltas=(comp-base[1][:,1:].mean(0)*wts).tolist())
    write(D/(label+'.json'),result)
    print(label,score,flush=True)


def report(stage):
    sources()
    rows=[]
    for i in range(8 if stage=='stress' else 10):
        name,*_=design(stage,i)
        label=f'{stage}-{name}-candidate'
        row=read(D/(label+'.json'))
        assert sha(D/(label+'.npz'))==row['sha256']
        with np.load(D/(label+'.npz')) as z:
            np.testing.assert_equal(row['score'],-z['reward'][:,0].mean())
        rows.append(row)
    primary=np.array([r['baseline'] for r in rows])
    cand=np.array([r['score'] for r in rows])
    loo=max(np.delete(cand-primary,i).mean() for i in range(len(rows)))
    gain=1-cand.sum()/primary.sum()
    wins=int((cand<primary).sum())
    worst=(cand/primary-1).max()
    passed=worst<=.05 if stage=='stress' else (gain>=.10 and wins>=8 and worst<=.03 and loo<=0.)
    write(D/f'{stage}-panel.json',dict(rows=rows,gain=gain,wins=wins,worst_relative_regression=worst,worst_loo=loo,passes=bool(passed)))
    print(stage,gain,wins,worst,passed,flush=True)


if __name__=='__main__':
    stage,mode=sys.argv[1:3]
    if mode=='report':
        report(stage)
    else:
        run(stage,int(mode),sys.argv[3])
