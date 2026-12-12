"""Rebuild completed development rewards and matching inputs independently."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings')
D=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for file,digest in read(D/'transfer-control/transfer-manifest.json').items():
    assert sha(file)==digest,file
panel=read(D/'transfer/dev-panel.json')
verified=[]
for row in panel['rows']:
    building,weather=row['pair']
    folder=R/f'results/vacancy-thermal-20261208/full-{building}-{weather}'
    metadata=read(folder/'metadata.json');summary=read(folder/'summary.json')
    assert sha(folder/'metadata.json')==summary['metadata_sha256']
    assert sha(folder/'trajectory.npz')==summary['trajectory_sha256']==row['baseline_sha256']
    source=Path(row['source']);assert sha(source)==row['sha256']
    with np.load(source) as z:obs,a,d,reward=[z[k] for k in ('observations','actions','discrete','reward')]
    with np.load(folder/'trajectory.npz') as z:base_obs,base_reward=z['observations'],z['reward']
    assert len(obs)==8641 and len(a)==len(d)==len(reward)==8640
    assert a.dtype==obs.dtype==np.float32 and d.dtype==np.int32
    assert np.isfinite(obs).all() and np.isfinite(a).all() and (abs(a)<=1).all() and np.isin(d,[0,1]).all()
    assert row['replayed_commands']==8640
    weights=np.array([metadata['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    for array in (reward,base_reward):
        serialized=array.astype(np.float32)
        np.testing.assert_array_equal(serialized.astype(float),array)
        ulps=abs(np.spacing(serialized).astype(float))
        rebuilt=array[:,1:]@weights
        bound=.5*(ulps[:,0]+ulps[:,1:]@abs(weights))+8*np.finfo(float).eps*(abs(rebuilt)+abs(array[:,0]))
        assert (abs(rebuilt+array[:,0])<=bound).all()
    score=float(-reward[:,0].mean());baseline=float(-base_reward[:,0].mean())
    assert row['score']==score and row['baseline']==baseline and row['gain']==1-score/baseline
    np.testing.assert_allclose(row['components'],reward[:,1:].mean(0)*weights,rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose(row['component_deltas'],(reward[:,1:].mean(0)-base_reward[:,1:].mean(0))*weights,rtol=1e-12,atol=1e-15)
    indices=[i for i,name in enumerate(metadata['meta']['observation_field_names']) if name.startswith(('hod_','dow_')) or name in ('num_occupants','comfort_mode_now','comfort_mode_soon') or 'outside_air_temperature' in name]
    np.testing.assert_array_equal(obs[0],base_obs[0])
    np.testing.assert_array_equal(obs[:,indices],base_obs[:,indices])
    verified.append(dict(pair=row['pair'],score=score,baseline=baseline,gain=1-score/baseline,source_sha256=sha(source),baseline_sha256=sha(folder/'trajectory.npz')))
primary=np.array([r['baseline'] for r in verified]);candidate=np.array([r['score'] for r in verified])
gain=float(1-candidate.sum()/primary.sum());wins=int((candidate<primary).sum())
worst=float((candidate/primary-1).max());loo=max(float(np.delete(candidate-primary,i).mean()) for i in range(10))
assert gain==panel['gain'] and wins==panel['wins'] and worst==panel['worst_relative_regression'] and loo==panel['worst_loo']
passes=gain>=.10 and wins>=8 and worst<=.03 and loo<=0
assert passes==panel['passes']
result=dict(integrity_passes=True,verified_cases=10,rows=verified,mean_gain=gain,wins=wins,worst_relative_regression=worst,worst_loo=loo,qualification_passes=passes,
    panel_sha256=sha(D/'transfer/dev-panel.json'),script_sha256=sha(Path(__file__)),
    scope='Reused local development10, fully paired monthly official rewards. Independent raw/source/metadata/input and reward algebra checks. Own command replay performed by frozen runner. No unseen Kaggle evidence.')
(D/'development-raw-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='rows'})
