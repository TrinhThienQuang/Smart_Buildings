"""Independently verify three monthly V95 diagnostic rollouts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'scripts')]
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
protocol=read(D/'protocol.json');rows=[]
for name,digest in read(D/'manifest.json').items():assert sha(Path(name))==digest,name
for building,weather in protocol['pairs']:
    receipt=read(D/f'{weather}.json');raw=D/f'{weather}.npz'
    assert receipt['pair']==[building,weather] and receipt['steps']==receipt['exact_replayed_commands']==8640
    assert sha(raw)==receipt['raw_sha256'] and receipt['manifest_sha256']==sha(D/'manifest.json')
    parent=Path(receipt['baseline_source']);assert sha(parent)==receipt['baseline_sha256']
    with np.load(raw) as z:obs,a,d,r=[z[k] for k in ('observations','actions','discrete','reward')]
    with np.load(parent) as z:bo,ba,bd,br=[z[k] for k in ('observations','actions','discrete','reward')]
    assert obs.shape==bo.shape and a.shape==ba.shape and d.shape==bd.shape and r.shape==br.shape
    assert a.dtype==np.float32 and d.dtype==np.int32
    assert np.isfinite(obs).all() and np.isfinite(a).all() and np.isfinite(r).all() and (abs(a)<=1).all() and np.isin(d,[0,1]).all()
    meta=read(R/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    for reward in (r,br):assert_reward_reconstruction(reward,weights)
    score=float(-r[:,0].mean());baseline=float(-br[:,0].mean());gain=1-score/baseline
    assert (score,baseline,gain)==(receipt['score'],receipt['baseline'],receipt['gain'])
    np.testing.assert_allclose(receipt['component_deltas'],(r[:,1:].mean(0)-br[:,1:].mean(0))*weights,rtol=1e-12,atol=1e-15)
    names=meta['meta']['observation_field_names'];idx=[i for i,name in enumerate(names) if name.startswith(('hod_','dow_')) or name in ('num_occupants','comfort_mode_now','comfort_mode_soon') or 'outside_air_temperature' in name]
    np.testing.assert_array_equal(obs[0],bo[0]);np.testing.assert_array_equal(obs[:,idx],bo[:,idx])
    changed=np.flatnonzero((a!=ba).any(1)|(d!=bd).any(1))
    rows.append(dict(**receipt,changed_command_steps=len(changed),first_changed_command=None if not len(changed) else int(changed[0]),components=(r[:,1:].mean(0)*weights).tolist(),raw=str(raw)))
paired=rows;pooled=1-sum(x['score'] for x in paired)/sum(x['baseline'] for x in paired);g=protocol['feedback_gate']
passes=all(x['gain']>=-g['maximum_pair_relative_regression_vs_v78'] for x in paired) and pooled>=g['minimum_pooled_gain_vs_v78']
V94=R/'experiments/evidence/v94-causal-opening-load-20261211'
assert read(V94/'report.json')['integrity_passes']
parents=[]
for row in rows:
    weather=row['pair'][1];old=read(V94/f'{weather}.json');source=V94/f'{weather}.npz'
    assert sha(source)==old['raw_sha256'] and old['exact_replayed_commands']==8640
    with np.load(source) as z:old_reward=z['reward']
    assert old['score']==float(-old_reward[:,0].mean())
    row['v94_score']=old['score'];row['v94_raw_sha256']=sha(source);row['gain_vs_v94']=1-row['score']/old['score'];parents.append(old['score'])
pooled_vs_v94=1-sum(row['score'] for row in rows)/sum(parents)
passes=passes and pooled_vs_v94>=g['minimum_pooled_gain_vs_v94']
result=dict(rows=rows,integrity_passes=True,passes_screen=passes,pooled_gain=pooled,pooled_gain_vs_v94=pooled_vs_v94,cold_gain_vs_v78=rows[0]['gain'],scope='Reused monthly train3 mechanism screen. No generalization or Kaggle score claim. Original fulltrain5 still required.',script_sha256=sha(Path(__file__)))
write(D/'report.json',result)
print({k:v for k,v in result.items() if k!='rows'},flush=True)
for row in rows:print(row['pair'],row['score'],row['gain'],row['component_deltas'],flush=True)
