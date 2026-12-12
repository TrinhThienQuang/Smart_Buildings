"""Locate remaining official comfort loss under startup vacancy in V78."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import hashlib
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[]
for stage,path in [('train',V78/'train/full-panel.json'),('dev',V78/'transfer/dev-panel.json')]:
    panel=read(path)
    for row in panel['rows']:
        building,weather=row['pair']
        source=Path(row['source']);digest=row['source_hash'] if stage=='train' else row['sha256']
        assert sha(source)==digest
        meta=read(R/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')
        with np.load(source) as z:obs,reward=z['observations'],z['reward']
        names=meta['meta']['observation_field_names'];mode=obs[:,names.index('comfort_mode_now')]>.5
        counts=obs[:,names.index('num_occupants')]
        session=0;empty=0;vacant=np.zeros(8640,bool);firsthour=np.zeros(8640,bool)
        for t in range(8640):
            session=session+1 if mode[t] else 0
            empty=empty+1 if mode[t] and abs(counts[t])<1e-8 else 0
            vacant[t]=empty>=3
            firsthour[t]=1<=session<=12
        future=np.r_[counts[2:],counts[-1]][:8640]>0
        mask=vacant&firsthour&future
        late=vacant&~firsthour&future
        weights=np.array([meta['weights'][key] for key in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
        comfort=reward[:,1]*weights[0]
        rows.append(dict(stage=stage,pair=[building,weather],source_sha256=digest,score=float(-reward[:,0].mean()),comfort=float(comfort.mean()),
            startup_vacant_arrival_calls=np.flatnonzero(mask).tolist(),startup_official_comfort=float(comfort[mask].sum()/8640),late_vacant_arrival_calls=int(late.sum()),late_official_comfort=float(comfort[late].sum()/8640),
            startup_fraction_of_total_score=float(comfort[mask].sum()/-reward[:,0].sum())))
result=dict(scope='Exploratory official comfort partition only. Future aggregate count is a grader diagnostic, never a policy input. First12 andgrace3 from existing V78, no threshold search. Existing coolingguard remains. Positive loss may need temperature-side diagnosis before a heating trial.',rows=rows,script_sha256=sha(Path(__file__)))
(D/'report.json').write_text(json.dumps(result,indent=2)+'\n')
for row in rows:print(row['stage'],row['pair'][1],row['startup_official_comfort'],row['startup_fraction_of_total_score'])
