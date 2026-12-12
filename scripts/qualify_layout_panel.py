"""Evaluate the frozen V60 policy on both fixed train horizons."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import random
import shutil
import importlib.metadata
from pathlib import Path
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode,compare_inputs,assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data,validate_action

D=ROOT/'experiments/evidence/v63-layout-panel-20261211'
COLD=ROOT/'experiments/evidence/v60-layout-load-recovery-20261211'
P=read(ROOT/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
KEYS=('observations','actions','discrete','reward')


def raw(path,n):
    with np.load(path) as z:
        return [z[k][:n+(k=='observations')] for k in KEYS]


def policy(meta,config,action_spec=None):
    return LayoutRecoveryPolicy(meta,action_spec,config,recovery_model=read(COLD/'model.json'),**P['options'])


def parity(p,tape):
    obs,a,d,_=tape
    for i in range(len(a)):
        cmd=p.get_action(obs[i])
        if not np.array_equal(cmd['continuous_action'],a[i]) or not np.array_equal(cmd['discrete_action'],d[i]):
            return i
    return None


def validate_inputs():
    assert read(COLD/'verification.json')['passes'] and all(sha(ROOT/f)==v for f,v in read(D/'manifest.json').items())


def simulate(b,w,n,m,prefix,base):
    assert shutil.disk_usage(ROOT).free>8*2**30
    assert m['python']==sys.version and all(importlib.metadata.version(k)==v for k,v in m['packages'].items())
    random.seed(P['seed'])
    np.random.seed(P['seed'])
    scenario=ROOT/'smart_buildings/training_scenarios'/b/w/'config.gin'
    env=load_hybrid_environment(scenario)
    env.metrics_path=None
    p=policy(create_building_meta_data(env,scenario.parent),m['config'],env.action_spec())
    current,_=env.reset(seed=P['seed'])
    np.testing.assert_array_equal(current,base[0])
    tape,aa,dd,rr=[current.copy()],[],[],[]
    original=env.reward_function.compute_reward
    def capture(info):
        r=original(info)
        rr.append([r.agent_reward_value,-r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission])
        return r
    env.reward_function.compute_reward=capture
    for i in range(n):
        cmd=p.get_action(current)
        a,d=cmd['continuous_action'],cmd['discrete_action']
        assert np.isfinite(a).all() and abs(a).max()<=1 and np.isin(d,[0,1]).all()
        current,reward,term,trunc,_=env.step(validate_action(cmd,env.action_spec()))
        assert not term and not trunc and reward==rr[-1][0]
        if prefix is not None and i<len(prefix[1]):
            for observed,expected in zip((current,a,d,rr[-1]),(prefix[0][i+1],prefix[1][i],prefix[2][i],prefix[3][i])):
                np.testing.assert_array_equal(observed,expected)
        tape.append(current.copy())
        aa.append(a.copy())
        dd.append(d.copy())
        if (i+1)%576==0:
            print(w,i+1,flush=True)
    return [np.asarray(x) for x in (tape,aa,dd,rr)]


def run(stage,index):
    validate_inputs()
    b,w=P['pairs'][index]
    n=4608 if stage=='screen' else 8640
    path=D/f'{stage}-{w}.json'
    assert not path.exists()
    ref=ROOT/'results/v32-joint-without-pressure-20261210'/f'screen-{b}-{w}'
    summary,m,_,_=episode(ref,P['options'],4608)
    if stage=='screen':
        if index==0:
            method='official V60 before shutoff'
            source=COLD/'fairbanks_1.npz'
            assert sha(source)==read(COLD/'report.json')['raw_sha256']
        else:
            method='exact V32 trajectory replay'
            source=ref/'trajectory.npz'
            assert sha(source)==summary['trajectory_sha256']
        tape=raw(source,n)
        difference=parity(policy(m['meta'],m['config']),tape)
        if index==0:
            assert difference is None
        prefix=None
    else:
        assert stage=='full' and read(D/'screen-panel.json')['passes']
        sm=read(D/f'screen-{w}.json')
        assert sha(ROOT/sm['source'])==sm['source_hash']
        prefix=raw(ROOT/sm['source'],4608)
        difference=0
    reference=ROOT/P['reference_roots']['v22']/f'full-{b}-{w}'
    _,_,base_obs,_=episode(reference,read(reference/'summary.json')['options'],8640)
    if difference is not None:
        method='official feedback'
        tape=simulate(b,w,n,m,prefix,base_obs)
        source=D/f'{stage}-{w}.npz'
        np.savez_compressed(source,**dict(zip(KEYS,tape)))
        assert parity(policy(m['meta'],m['config']),tape) is None
    obs,a,d,r=tape
    assert len(r)==n and len(obs)==n+1 and a.dtype==np.float32 and np.isfinite(a).all() and np.isin(d,[0,1]).all()
    weights=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    weights/=weights.sum()
    assert_reward_reconstruction(r,weights)
    references={}
    for key,parent in P['reference_roots'].items():
        loc=ROOT/parent/f'full-{b}-{w}'
        if key!='v22':
            episode(loc,read(loc/'summary.json')['options'],8640)
        references[key]=compare_inputs(m,obs,loc)
    validate_inputs()
    row=dict(pair=[b,w],steps=n,method=method,source=str(source.relative_to(ROOT)),source_hash=sha(source),score=float(-r[:,0].mean()),
             components=(r[:,1:].mean(0)*weights).tolist(),references=references,
             first_nonmatching_v32_step=difference if stage=='screen' else None,full_prefix_verified=stage=='full')
    write(path,row)
    print(w,method,row['score'],flush=True)


def report(stage):
    validate_inputs()
    rows=[read(D/f'{stage}-{w}.json') for _,w in P['pairs']]
    for row in rows:
        assert sha(ROOT/row['source'])==row['source_hash']
        with np.load(ROOT/row['source']) as z:
            np.testing.assert_equal(row['score'],-z['reward'][:row['steps'],0].mean())
    primary=np.array([r['references']['v22'][0] for r in rows])
    aligned=np.array([r['references']['aligned'][0] for r in rows])
    candidate=np.array([r['score'] for r in rows])
    delta=candidate-primary
    gain=1-candidate.sum()/primary.sum()
    loo=max(np.delete(delta,i).mean() for i in range(len(rows)))
    wins=int((delta<0).sum())
    g=P['gate']
    passed=bool(gain>=g['minimum_mean_score_reduction'] and wins>=g['minimum_pair_wins'] and loo<=g['worst_leave_one_out_mean_delta_max']
                and (candidate/primary-1).max()<=g['maximum_pair_relative_regression'] and (candidate/aligned-1).max()<=g['maximum_pair_relative_regression_vs_aligned'])
    write(D/f'{stage}-panel.json',dict(rows=rows,mean_gain=gain,mean_score=candidate.mean(),mean_v22=primary.mean(),
            pair_gains=(1-candidate/primary).tolist(),comfort_delta_vs_v22=[r['components'][0]-r['references']['v22'][1] for r in rows],
            wins=wins,worst_loo_delta=loo,cold_share=float(primary[0]/primary.sum()),passes=passed))
    print(gain,wins,loo,passed,flush=True)


if __name__=='__main__':
    stage=sys.argv[1]
    assert stage in ('screen','full')
    if sys.argv[2]=='report':
        report(stage)
    else:
        run(stage,int(sys.argv[2]))
