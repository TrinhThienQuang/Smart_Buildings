"""Independently check completed full cold feedback arrays and phase budgets."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'scripts'),str(R)]
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
receipt=read(D/'cold-report.json')
for name,digest in read(D/'cold-manifest.json').items():
    assert sha(Path(name))==digest,name
raw=D/'cold-trajectory.npz';assert sha(raw)==receipt['raw_sha256']
parent=read(R/'experiments/evidence/v78-startup-cooling-guard-20261211/train/full-fairbanks_1.json')
source=Path(parent['source']);assert sha(source)==parent['source_hash']
meta=read(R/'results/vacancy-thermal-20261208/full-building_train_1-fairbanks_1/metadata.json')
with np.load(raw) as z:obs,actions,discrete,reward=[z[k] for k in ('observations','actions','discrete','reward')]
with np.load(source) as z:base_obs,base_actions,base_discrete,base_reward=[z[k] for k in ('observations','actions','discrete','reward')]
assert len(obs)==8641 and len(reward)==len(actions)==len(discrete)==8640
assert obs.dtype==actions.dtype==np.float32 and discrete.dtype==np.int32
assert np.isfinite(obs).all() and np.isfinite(actions).all() and (abs(actions)<=1).all() and np.isin(discrete,[0,1]).all()
weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
for array in (reward,base_reward):assert_reward_reconstruction(array,weights)
assert receipt['score']==float(-reward[:,0].mean())
comparison=receipt['comparisons']['v78']
assert comparison['score']==float(-base_reward[:,0].mean())
assert comparison['gain']==1-receipt['score']/comparison['score']
np.testing.assert_allclose(comparison['component_deltas'],(reward[:,1:].mean(0)-base_reward[:,1:].mean(0))*weights,rtol=1e-12,atol=1e-15)
fields=meta['meta']['observation_field_names']
indices=[i for i,name in enumerate(fields) if name.startswith(('hod_','dow_')) or name in ('num_occupants','comfort_mode_now','comfort_mode_soon') or 'outside_air_temperature' in name]
np.testing.assert_array_equal(obs[:,indices],base_obs[:,indices]);np.testing.assert_array_equal(obs[0],base_obs[0])
changed=np.flatnonzero(np.any(actions!=base_actions,axis=1)|np.any(discrete!=base_discrete,axis=1))
first=int(changed[0]) if len(changed) else None
if first is not None:
    np.testing.assert_array_equal(obs[:first+1],base_obs[:first+1])
    np.testing.assert_array_equal(reward[:first],base_reward[:first])
phase=obs[:-1,fields.index('comfort_mode_now')]>.5
partitions={}
for label,mask in [('comfort',phase),('outside_comfort',~phase)]:
    partitions[label]=dict(steps=int(mask.sum()),net_mean_score_delta=float((base_reward[mask,0]-reward[mask,0]).sum()/8640),
        component_deltas=((reward[mask,1:]-base_reward[mask,1:]).sum(0)*weights/8640).tolist())
result=dict(integrity_passes=True,source_sha256=sha(raw),parent_sha256=sha(source),changed_command_steps=len(changed),first_changed_command=first,
    partitions=partitions,partition_limit='Descriptive accounting on evolved trajectories. A later phase can carry effects from earlier actions.',
    cold_total_score_improves=receipt['cold_total_score_improves'],exact_own_replay_verified_by_runner=receipt['exact_replayed_commands'],script_sha256=sha(Path(__file__)))
write(D/'cold-audit.json',result);print(result,flush=True)
