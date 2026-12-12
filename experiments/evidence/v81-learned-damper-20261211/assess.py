"""Evaluate the frozen two-pair total-reward screen, preserving failures."""
import json
from pathlib import Path
import sys
import numpy as np
D=Path(__file__).resolve().parent
R=Path('/home/sora/Downloads/Smart_Buildings')
sys.path.insert(0,str(R/'scripts'))
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
protocol=read(D/'protocol.json')
for source,digest in read(D/'manifest.json').items():
    assert sha(Path(source))==digest
rows=[]
for b,w in protocol['pairs']:
    row=read(D/f'{w}.json')
    raw=D/f'{w}.npz'
    assert row['pair']==[b,w] and row['steps']==protocol['steps']
    assert row['raw_sha256']==sha(raw) and row['manifest_sha256']==sha(D/'manifest.json')
    assert row['exact_replayed_commands']==row['steps']
    metadata=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')
    weights=np.array([metadata['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    with np.load(raw) as z:
        reward=z['reward'];assert len(reward)==row['steps']
    assert_reward_reconstruction(reward,weights)
    assert row['score']==float(-reward[:,0].mean())
    baseline=Path(row['baseline_source'])
    assert sha(baseline)==row['baseline_sha256']
    with np.load(baseline) as z:
        base=z['reward'][:row['steps']]
    assert row['baseline']==float(-base[:,0].mean())
    assert row['gain']==1-row['score']/row['baseline']
    np.testing.assert_allclose(row['component_deltas'],(reward[:,1:].mean(0)-base[:,1:].mean(0))*weights,rtol=1e-12,atol=1e-15)
    rows.append(row)
gain=1-sum(r['score'] for r in rows)/sum(r['baseline'] for r in rows)
worst=max(-r['gain'] for r in rows)
checks=dict(pooled_gain=gain>=protocol['gate']['minimum_pooled_gain_vs_v78'],pair_regression=worst<=protocol['gate']['maximum_pair_regression'])
write(D/'report.json',dict(rows=rows,pooled_gain=gain,worst_pair_regression=worst,checks=checks,passes=all(checks.values()),scope='Ten-day local official feedback screen, no notebook or Kaggle qualification',verifier_sha256=sha(Path(__file__))))
print(gain,worst,checks,flush=True)
