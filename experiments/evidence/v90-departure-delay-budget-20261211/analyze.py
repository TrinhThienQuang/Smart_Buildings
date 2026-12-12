"""Measure the two remaining debounce calls after a late-session zero count."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,hashlib
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[]
for stage,path in [('train',V78/'train/full-panel.json'),('dev',V78/'transfer/dev-panel.json')]:
 for row in read(path)['rows']:
    b,w=row['pair'];source=Path(row['source']);digest=row['source_hash'] if stage=='train' else row['sha256'];assert sha(source)==digest
    meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');names=meta['meta']['observation_field_names']
    with np.load(source) as z:obs,r=z['observations'],z['reward']
    mode=obs[:,names.index('comfort_mode_now')]>.5;count=obs[:,names.index('num_occupants')]
    empty=0;phase=0;mask=np.zeros(8640,bool)
    for t in range(8640):
        phase=phase+1 if mode[t] else 0
        empty=empty+1 if mode[t] and abs(count[t])<1e-8 else 0
        mask[t]=phase>12 and 1<=empty<=2
    indices=np.flatnonzero(mask)
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    ec=r[:,2:]@weights[1:]
    violation=[int(t) for t in indices if count[t+1]>0 or count[min(t+2,8640)]>0]
    rows.append(dict(stage=stage,pair=[b,w],calls=indices.tolist(),future_positive_count_violations=violation,
        gross_energy_mean_score=float(ec[mask].sum()/8640),reference_score=float(-r[:,0].mean()),
        gross_energy_fraction=float(ec[mask].sum()/-r[:,0].sum()),source_sha256=digest))
aggregates={}
for stage in ['train','dev']:
 group=[r for r in rows if r['stage']==stage]
 aggregates[stage]=dict(gross_energy_fraction=sum(r['gross_energy_mean_score'] for r in group)/sum(r['reference_score'] for r in group),
    eligible_calls=sum(len(r['calls']) for r in group),future_positive_count_violations=sum(len(r['future_positive_count_violations']) for r in group))
result=dict(rows=rows,aggregates=aggregates,scope='Exploratory instantaneous energy window. Future count is grader only. No prediction/control implementation or attainable saving/global bound claimed. Thermal rebound/recovery and shared plant effects remain.',script_sha256=sha(Path(__file__)))
(D/'report.json').write_text(json.dumps(result,indent=2)+'\n')
print(aggregates)
