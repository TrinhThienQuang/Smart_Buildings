"""Rebuild strict prescreen gates and the originally diagnosed arrival penalties."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'scripts'))
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
report=read(D/'report.json');protocol=read(D/'protocol.json')
for source,digest in read(D/'manifest.json').items():assert sha(Path(source))==digest,source
original=read(R/'experiments/evidence/v88-startup-heating-diagnostic-20261211/report.json')
rows=[]
for receipt in report['rows']:
    building,weather=receipt['pair'];raw=D/f'{weather}.npz'
    assert sha(raw)==receipt['raw_sha256']
    source=Path(receipt['baseline_source']);assert sha(source)==receipt['baseline_sha256']
    with np.load(raw) as z:obs,actions,discrete,reward=[z[k] for k in ('observations','actions','discrete','reward')]
    with np.load(source) as z:base_obs,base_reward=z['observations'],z['reward']
    metadata=read(R/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')
    assert obs.shape==base_obs.shape and len(reward)==8640 and receipt['exact_replayed_commands']==8640
    assert actions.dtype==np.float32 and discrete.dtype==np.int32
    assert np.isfinite(actions).all() and (abs(actions)<=1).all() and np.isin(discrete,[0,1]).all()
    weights=np.array([metadata['weights'][key] for key in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    for array in (reward,base_reward):assert_reward_reconstruction(array,weights)
    assert receipt['score']==float(-reward[:,0].mean()) and receipt['baseline']==float(-base_reward[:,0].mean())
    np.testing.assert_allclose(receipt['component_deltas'],(reward[:,1:].mean(0)-base_reward[:,1:].mean(0))*weights,rtol=1e-12,atol=1e-15)
    names=metadata['meta']['observation_field_names']
    indices=[i for i,name in enumerate(names) if name.startswith(('hod_','dow_')) or name in ('num_occupants','comfort_mode_now','comfort_mode_soon') or 'outside_air_temperature' in name]
    np.testing.assert_array_equal(obs[0],base_obs[0]);np.testing.assert_array_equal(obs[:,indices],base_obs[:,indices])
    diagnostic=next(r for r in original['rows'] if r['pair']==[building,weather])
    calls=diagnostic['startup_vacant_arrival_calls']
    previous=(base_reward[calls,1]*weights[0])
    actual=(reward[calls,1]*weights[0])
    rows.append(dict(pair=[building,weather],gain_vs_v78=receipt['gain'],targeted_calls=calls,
        previous_comfort=previous.tolist(),actual_comfort=actual.tolist(),
        corrected_targeted_mean_comfort=float((previous-actual).sum()/8640),
        all_month_component_deltas=receipt['component_deltas'],raw_sha256=sha(raw)))
both=all(row['gain']>0 for row in report['rows'])
pooled=1-sum(r['score'] for r in report['rows'])/sum(r['baseline'] for r in report['rows'])
assert pooled==report['pooled_gain']
passed=both and pooled>=protocol['gate']['minimum_pooled_gain_vs_v78']
result=dict(integrity_passes=True,each_pair_strictly_improves=both,pooled_gain=pooled,passes_prescreen=passed,rows=rows,
    scope='Independent raw/reward/input and originally diagnosed arrival-call check. Reused local diagnostic pairs, no hidden or Kaggle inference. Own action replay performed by frozen runner.',
    stricter_gate_note='The frozen generic assessor permits zero regression on a pair. This independent check also enforces the protocol requirement of strictly positive gain on each pair.',
    report_sha256=sha(D/'report.json'),script_sha256=sha(Path(__file__)))
write(D/'prescreen-assessment.json',result);print(result,flush=True)
