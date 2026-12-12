"""Distinguish cold and hot room deficits at the remaining startup penalties."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(V78),str(R/'scripts'),str(R)]
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
from assess_predictive_trials import read,write,sha
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options']
options['recovery_model']=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json')
rows=[]
for row in read(D/'report.json')['rows']:
    if row['startup_official_comfort']<=0:continue
    b,w=row['pair'];receipt=read(V78/f'transfer/dev-{w}-candidate.json')
    source=Path(receipt['source']);assert sha(source)==receipt['sha256']==row['source_sha256']
    metadata=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')
    p=StartupCoolingGuardPolicy(metadata['meta'],None,metadata['config'],**options)
    with np.load(source) as z:obs,reward=z['observations'],z['reward']
    for t in row['startup_vacant_arrival_calls']:
        temperature=obs[t+2,p.t_indices].astype(float)*p._zone_std+p._zone_mean
        lower=obs[t,[z['lo_idx'] for z in p.zones]]
        upper=obs[t,[z['hi_idx'] for z in p.zones]]
        cold=np.maximum(lower-temperature,0)
        hot=np.maximum(temperature-upper,0)
        rows.append(dict(pair=[b,w],step=t,day=t//288,
            current_count=float(obs[t,p.occupancy_index]),next_count=float(obs[t+1,p.occupancy_index]),second_next_count=float(obs[t+2,p.occupancy_index]),
            cold_room_count=int((cold>0).sum()),cold_max=float(cold.max()),cold_mean=float(cold.mean()),
            hot_room_count=int((hot>0).sum()),hot_max=float(hot.max()),hot_mean=float(hot.mean()),official_comfort=float(reward[t,1]*.6),source_sha256=sha(source)))
write(D/'temperature-sides.json',dict(rows=rows,scope='Future delayed reports are grader-only room temperature diagnostics. No per-room occupancy or future data reaches the controller.',script_sha256=sha(Path(__file__))))
for row in rows:print(row['pair'][1],row['step'],row['cold_max'],row['hot_max'],row['official_comfort'])
