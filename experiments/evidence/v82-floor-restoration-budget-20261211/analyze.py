"""Retrospective budget for the existing floor-restoration time window."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,hashlib
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings')
D=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
cases=[('building_train_1','fairbanks_1','train'),('building_train_4','denver_2','train'),('building_train_7','fairbanks_7','dev'),('building_train_8','fairbanks_8','dev')]
rows=[]
for building,weather,stage in cases:
    metadata=read(R/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')
    if stage=='train':
        receipt_path=R/f'experiments/evidence/v78-startup-cooling-guard-20261211/train/full-{weather}.json'
        receipt=read(receipt_path);source=Path(receipt['source']);digest=receipt['source_hash']
    else:
        receipt_path=R/f'experiments/evidence/v65-layout-transfer-20261211/dev-{weather}-candidate.json'
        receipt=read(receipt_path);source=receipt_path.with_suffix('.npz');digest=receipt['sha256']
    assert sha(source)==digest
    names=metadata['meta']['observation_field_names']
    with np.load(source) as z:obs,rewards=z['observations'],z['reward']
    weights=np.array([metadata['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    mode=obs[:-1,names.index('comfort_mode_now')]>.5
    soon=obs[:-1,names.index('comfort_mode_soon')]>.5
    hour=(np.arctan2(obs[:-1,names.index('hod_sin_000')],obs[:-1,names.index('hod_cos_000')])%(2*np.pi))*24/(2*np.pi)
    dow=(np.rint((np.arctan2(obs[:-1,names.index('dow_sin_000')],obs[:-1,names.index('dow_cos_000')])%(2*np.pi))*7/(2*np.pi))).astype(int)%7
    count=obs[:-1,names.index('num_occupants')]
    opening=None;previous=False;remaining=np.full(len(mode),np.nan)
    for t in range(len(mode)):
        if soon[t] and not mode[t] and not previous:opening=(float(hour[t])+1)%24
        previous=bool(soon[t])
        if opening is None or mode[t] or soon[t] or count[t]>1e-8:continue
        offset=(opening-metadata['meta']['morning_start_hour']+12)%24-12
        day=(dow[t]+int(np.floor((hour[t]-offset)/24)))%7
        local=(hour[t]-offset)%24
        days_forward=int(local>=metadata['meta']['morning_start_hour'])
        while (day+days_forward)%7>=5:days_forward+=1
        remaining[t]=24*days_forward+metadata['meta']['morning_start_hour']-local
    ec=rewards[:,2:]@weights[1:]
    total=-rewards[:,0].sum()
    parts={}
    for label,lo,hi in [('ramp6to3',3.,6.),('last3to1',1.,3.),('deep_before6',6.,1e9)]:
        mask=(remaining>lo+1e-4)&(remaining<=hi+1e-4)
        parts[label]=dict(calls=int(mask.sum()),active_calls=int((mask&(ec>1e-10)).sum()),gross_energy_carbon_share=float(ec[mask].sum()/total),gross_mean_score=float(ec[mask].sum()/len(rewards)))
    rows.append(dict(building=building,weather=weather,controller='V78' if stage=='train' else 'V60',source=str(source),sha256=digest,score=float(total/len(rewards)),parts=parts))
report=dict(scope='Exploratory retrospective timing partition only, no causal gain or global bound. Clock rules reproduce the existing deep-floor next-opening calendar. Actual reward captures include every physical load; no private state or new simulator rollout.',rows=rows,script_sha256=sha(Path(__file__)))
(D/'report.json').write_text(json.dumps(report,indent=2)+'\n')
for row in rows:print(row['weather'],row['parts'])
