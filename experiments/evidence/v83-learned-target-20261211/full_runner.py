"""Extend a passing fixed learned-target screen to complete monthly episodes."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings')
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(R/'scripts'),str(R)]
import qualify_layout_panel as qualification
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
spec=importlib.util.spec_from_file_location('frozen_v83_screen',D/'run.py')
screen=importlib.util.module_from_spec(spec);spec.loader.exec_module(screen)


def check():
    for name,digest in read(D/'full-manifest.json').items():
        assert sha(Path(name))==digest,name
    screen.check()


def prerequisite():
    report=read(D/'report.json')
    assert report['passes']
    primary=[];candidates=[]
    for row in report['rows']:
        assert row==read(D/f'{row["pair"][1]}.json')
        raw=D/f'{row["pair"][1]}.npz'
        assert sha(raw)==row['raw_sha256']
        assert row['manifest_sha256']==sha(D/'manifest.json')
        with np.load(raw) as z:
            assert row['score']==float(-z['reward'][:,0].mean())
        primary.append(row['baseline']);candidates.append(row['score'])
    gain=1-sum(candidates)/sum(primary)
    assert gain==report['pooled_gain'] and gain>=.005
    assert max(c/p-1 for c,p in zip(candidates,primary))<=.01
    return {str(D/'report.json'):sha(D/'report.json'),
            **{str(D/f'{row["pair"][1]}{suffix}'):sha(D/f'{row["pair"][1]}{suffix}') for row in report['rows'] for suffix in ('.npz','.json')}}


def run(index):
    check();bindings=prerequisite()
    building,weather=screen.PAIRS[index]
    destination=D/f'full-{weather}.json';assert not destination.exists()
    folder=R/f'results/vacancy-thermal-20261208/full-{building}-{weather}'
    sm,m,base_obs,base_reward=qualification.episode(folder,read(folder/'summary.json')['options'],8640)
    prefix=qualification.raw(D/f'{weather}.npz',2880)
    def policy(facing,config,action_spec=None):
        from harness import json_metadata
        assert json.loads(json.dumps(facing,default=json_metadata))==m['meta']
        assert config==m['config']
        return screen.build(m,action_spec)
    qualification.policy=policy
    tape=qualification.simulate(building,weather,8640,m,prefix,base_obs)
    assert qualification.parity(screen.build(m),tape) is None
    current=read(D/f'{weather}.json')
    baseline_source=Path(current['baseline_source'])
    assert sha(baseline_source)==current['baseline_sha256']
    with np.load(baseline_source) as z:
        parent_reward=z['reward'];assert len(parent_reward)==8640
    weights=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    reward=tape[3]
    for r in [reward,parent_reward,base_reward]:assert_reward_reconstruction(r,weights)
    qualification.compare_inputs(m,tape[0],folder)
    check()
    for name,digest in bindings.items():assert sha(Path(name))==digest
    raw=destination.with_suffix('.npz');assert not raw.exists()
    np.savez_compressed(raw,**dict(zip(qualification.KEYS,tape)))
    score=float(-reward[:,0].mean())
    comparisons={label:dict(score=float(-r[:,0].mean()),gain=1-score/float(-r[:,0].mean()),component_deltas=((reward[:,1:].mean(0)-r[:,1:].mean(0))*weights).tolist()) for label,r in [('v78',parent_reward),('v22',base_reward)]}
    write(destination,dict(pair=[building,weather],steps=8640,score=score,comparisons=comparisons,source_sha256=sha(raw),full_manifest_sha256=sha(D/'full-manifest.json'),prefix_exact=2880,exact_replayed_commands=8640,scope='Reused local monthly validation, no notebook or Kaggle qualification'))
    print(weather,score,comparisons,flush=True)


if __name__=='__main__':run(int(sys.argv[1]))
