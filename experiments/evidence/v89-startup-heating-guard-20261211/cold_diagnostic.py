"""Independent full-month cold cost diagnostic for startup heating protection."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,json
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
from policy import StartupHeatingGuardPolicy
from harness import json_metadata
import qualify_layout_panel as qualification
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction


def check():
    for source,digest in read(D/'cold-manifest.json').items():
        assert sha(Path(source))==digest,source
    assert read(D/'check.json')['passes']


def build(facing,config,action_spec=None):
    options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options']
    return StartupHeatingGuardPolicy(facing,action_spec,config,
       recovery_model=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json'),**options)


def main():
    check()
    assert not (D/'cold-report.json').exists()
    folder=R/'results/vacancy-thermal-20261208/full-building_train_1-fairbanks_1'
    sm,meta,base_obs,base_reward=qualification.episode(folder,read(folder/'summary.json')['options'],8640)
    parent_receipt=read(V78/'train/full-fairbanks_1.json')
    parent_source=Path(parent_receipt['source']);assert sha(parent_source)==parent_receipt['source_hash']
    with np.load(parent_source) as z:parent_obs,parent_reward=z['observations'],z['reward']
    def checked_policy(facing,config,action_spec=None):
        assert json.loads(json.dumps(facing,default=json_metadata))==meta['meta']
        assert config==meta['config']
        return build(facing,config,action_spec)
    qualification.policy=checked_policy
    tape=qualification.simulate('building_train_1','fairbanks_1',8640,meta,None,base_obs)
    verifier=build(meta['meta'],meta['config'])
    assert qualification.parity(verifier,tape) is None
    changed=verifier.heating_guard_zone_calls
    assert changed>0
    obs,actions,discrete,reward=tape
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    for r in [reward,parent_reward,base_reward]:assert_reward_reconstruction(r,weights)
    qualification.compare_inputs(meta,obs,folder)
    check()
    raw=D/'cold-trajectory.npz';assert not raw.exists()
    np.savez_compressed(raw,**dict(zip(qualification.KEYS,tape)))
    score=float(-reward[:,0].mean())
    comparison={name:dict(score=float(-r[:,0].mean()),gain=1-score/float(-r[:,0].mean()),component_deltas=((reward[:,1:].mean(0)-r[:,1:].mean(0))*weights).tolist()) for name,r in [('v78',parent_reward),('v22',base_reward)]}
    result=dict(pair=['building_train_1','fairbanks_1'],steps=8640,score=score,comparisons=comparison,
        raw_sha256=sha(raw),manifest_sha256=sha(D/'cold-manifest.json'),exact_replayed_commands=8640,
        heating_guard_zone_calls=changed,cold_total_score_improves=comparison['v78']['gain']>0,
        scope='Independent monthly known-cold cost tradeoff under frozen V89. No promotion, notebook or Kaggle qualification follows from this diagnostic.')
    write(D/'cold-report.json',result);print(result,flush=True)


if __name__=='__main__':main()
