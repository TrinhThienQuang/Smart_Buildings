"""Separate raw-score, component and exogenous checks on the frozen stress panel."""
import json
import hashlib
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings')
D=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
panel=read(D/'transfer/stress-panel.json')
rows=[]
for i,row in enumerate(panel['rows']):
    building,weather=row['pair']
    source=Path(row['source'])
    assert sha(source)==row['sha256']
    meta=read(R/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    baseline=(R/'results/v23-stress-20261209'/('v22-'+row['case'])/'trajectory.npz' if i<4 else R/f'experiments/evidence/v65-layout-transfer-20261211/stress-{row["case"]}-v22.npz')
    assert sha(baseline)==row['baseline_sha256']
    with np.load(source) as z:obs,a,d,reward=z['observations'],z['actions'],z['discrete'],z['reward']
    with np.load(baseline) as z:base_obs,base_reward=z['observations'],z['reward']
    assert len(obs)==len(reward)+1 and len(reward)==row['steps'] and row['replayed_commands']==len(reward)
    assert row['score']==float(-reward[:,0].mean()) and row['baseline']==float(-base_reward[:,0].mean())
    assert (abs(a)<=1).all() and np.isin(d,[0,1]).all()
    np.testing.assert_allclose(row['components'],reward[:,1:].mean(0)*weights,rtol=1e-12,atol=1e-15)
    names=meta['meta']['observation_field_names']
    indices=[k for k,name in enumerate(names) if name.startswith(('hod_','dow_')) or name in ('num_occupants','comfort_mode_now','comfort_mode_soon') or 'outside_air_temperature' in name]
    np.testing.assert_array_equal(obs[:,indices],base_obs[:,indices])
    np.testing.assert_array_equal(obs[0],base_obs[0])
    rows.append(dict(case=row['case'],score=row['score'],baseline=row['baseline'],source_sha256=sha(source),baseline_sha256=sha(baseline)))
primary=np.array([r['baseline'] for r in rows]);candidate=np.array([r['score'] for r in rows])
gain=float(1-candidate.sum()/primary.sum())
assert gain==panel['gain'] and panel['passes'] and panel['wins']==8
report=dict(integrity_passes=True,verified_cases=8,gain=gain,rows=rows,
    scope='Separate raw-score/component/exogenous audit. Runner performs complete own action replay and frozen source verification. No hidden or Kaggle inference.',
    correction='Initial independent aggregation used Python sum and differed from NumPy reduction by1.1e-16. Rebuilt with runner arithmetic after all per-case raw checks passed. No score or gate was changed.',
    script_sha256=sha(Path(__file__)),panel_sha256=sha(D/'transfer/stress-panel.json'))
(D/'stress-raw-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('Stress raw audit passes',gain)
